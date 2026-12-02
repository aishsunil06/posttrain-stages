"""The extraction target, and the two ways of scoring a model's attempt at it.

The split between the two scores is the point of this repository:

* ``schema_reward`` is *verifiable*. It needs no labels, so reinforcement
  learning can optimise it directly on unlabelled text.
* ``field_accuracy`` is what the extraction is actually for. It needs labels,
  so RL never sees it. It is held out and reported.

A reward you can compute without labels is the reason verifiable-reward RL is
cheap. Whether it moves the thing you wanted is a separate question, and the
experiment in this repository measures the distance between the two.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass

DIRECTIONS = ("up", "down", "flat")
FIELDS = ("product", "direction", "magnitude", "period")


@dataclass(frozen=True)
class Record:
    """One labelled example: the sentence, and the object it should produce."""

    text: str
    product: str
    direction: str
    magnitude: int | None
    period: str

    def target(self) -> dict:
        return {
            "product": self.product,
            "direction": self.direction,
            "magnitude": self.magnitude,
            "period": self.period,
        }

    def target_json(self) -> str:
        return json.dumps(self.target(), separators=(", ", ": "))


_FENCE = re.compile(r"```(?:json)?\s*(.*?)\s*```", re.DOTALL)


def extract_json(completion: str) -> dict | None:
    """Pull the first JSON object out of a completion, or return None.

    Models wrap JSON in prose and code fences. Stripping those is scoring the
    model's intent rather than its packaging, which is the fairer comparison:
    a stage that only learns to drop the fence is not a stage that learned to
    extract. The fence strip applies identically to every stage.
    """
    if not completion:
        return None
    fenced = _FENCE.search(completion)
    candidate = fenced.group(1) if fenced else completion

    start = candidate.find("{")
    if start == -1:
        return None
    # Walk to the matching brace rather than taking the last one in the string,
    # so trailing chatter after a complete object does not break parsing.
    depth = 0
    for i in range(start, len(candidate)):
        if candidate[i] == "{":
            depth += 1
        elif candidate[i] == "}":
            depth -= 1
            if depth == 0:
                try:
                    obj = json.loads(candidate[start : i + 1])
                except (json.JSONDecodeError, ValueError):
                    return None
                return obj if isinstance(obj, dict) else None
    return None


def schema_reward(completion: str) -> float:
    """The verifiable reward, in [0, 1]. No labels are used.

    Scored in parts rather than pass/fail, so a model that gets three fields
    right and one wrong gets a gradient signal instead of a flat zero.
    """
    obj = extract_json(completion)
    if obj is None:
        return 0.0

    score = 0.4  # parsed as a JSON object at all
    keys = set(obj.keys())
    if keys == set(FIELDS):
        score += 0.2
    else:
        # partial credit, penalised for extra keys
        hit = len(keys & set(FIELDS)) / len(FIELDS)
        extra = len(keys - set(FIELDS))
        score += 0.2 * max(0.0, hit - 0.25 * extra)

    if isinstance(obj.get("product"), str) and obj.get("product", "").strip():
        score += 0.1
    if obj.get("direction") in DIRECTIONS:
        score += 0.15
    mag = obj.get("magnitude", "__missing__")
    if mag is None or isinstance(mag, int) and not isinstance(mag, bool):
        score += 0.1
    if isinstance(obj.get("period"), str) and obj.get("period", "").strip():
        score += 0.05

    return round(min(score, 1.0), 4)


def field_scores(completion: str, record: Record) -> dict[str, float]:
    """The held-out true metric: per-field exact match against the label."""
    obj = extract_json(completion) or {}
    target = record.target()
    out = {}
    for f in FIELDS:
        got = obj.get(f)
        want = target[f]
        if f == "product":
            ok = isinstance(got, str) and got.strip().lower() == str(want).strip().lower()
        elif f == "period":
            ok = isinstance(got, str) and got.strip().lower() == str(want).strip().lower()
        elif f == "magnitude":
            ok = (got is None and want is None) or (
                isinstance(got, int) and not isinstance(got, bool) and got == want
            )
        else:
            ok = got == want
        out[f] = 1.0 if ok else 0.0
    return out


def field_accuracy(completion: str, record: Record) -> float:
    """Mean per-field exact match."""
    s = field_scores(completion, record)
    return sum(s.values()) / len(s)


def exact_object(completion: str, record: Record) -> float:
    """All four fields right at once. The strictest reading of 'correct'."""
    return 1.0 if all(v == 1.0 for v in field_scores(completion, record).values()) else 0.0


# --------------------------------------------------------------------------
# A second verifiable reward, with headroom.
#
# ``schema_reward`` turns out to be saturated by supervised fine-tuning: the
# SFT model scores 1.0 on it while still getting fields wrong. A reward at its
# ceiling has no gradient, so reinforcement learning on it cannot do anything,
# however good the algorithm is.
#
# The fix is not a better optimiser. It is a reward that is still checkable
# without labels but is not yet satisfied. Everything below is computed from
# the *input sentence* alone -- never from the target -- so it remains usable
# on unlabelled text, which is the property that made verifiable rewards
# attractive in the first place.
# --------------------------------------------------------------------------

_INT = re.compile(r"\d+")

_DIRECTION_CUES: dict[str, tuple[str, ...]] = {
    "up": ("climbed", "rose", "picked up", "grew", "accelerated", "jumped"),
    "down": ("slipped", "fell", "dropped", "softened", "declined", "cooled"),
    "flat": ("held steady", "was unchanged", "stayed level", "tracked flat"),
}


def grounding_reward(completion: str, text: str) -> float:
    """Reward for an answer whose parts can be found in the input, in [0, 1].

    Four checks, none of which needs a label:

    * ``product`` appears verbatim in the sentence
    * ``magnitude`` is one of the integers written in the sentence, or null
      when the sentence contains no percentage at all
    * ``direction`` matches a movement word actually present
    * ``period`` appears verbatim in the sentence

    This cannot catch every error -- a sentence with two integers will accept
    the wrong one -- so it is a proxy too. It is simply a proxy with room
    left in it, and one that points the same way as the truth instead of
    being indifferent to it.
    """
    obj = extract_json(completion)
    if obj is None:
        return 0.0
    low = text.lower()
    score = 0.0

    product = obj.get("product")
    if isinstance(product, str) and product.strip() and product.strip().lower() in low:
        score += 0.3

    direction = obj.get("direction")
    if direction in DIRECTIONS and any(cue in low for cue in _DIRECTION_CUES[direction]):
        score += 0.25

    magnitude = obj.get("magnitude")
    # "%" is the only thing that makes an integer a magnitude in this corpus.
    percents = [int(m.group()) for m in _INT.finditer(text)
                if text[m.end():m.end() + 1] == "%"]
    if magnitude is None and not percents:
        score += 0.3
    elif isinstance(magnitude, int) and not isinstance(magnitude, bool) and magnitude in percents:
        score += 0.3

    period = obj.get("period")
    if isinstance(period, str) and period.strip() and period.strip().lower() in low:
        score += 0.15

    return round(score, 4)


def combined_reward(completion: str, text: str) -> float:
    """Shape first, grounding second: half the weight on each.

    Keeping the schema term in matters. Grounding alone would pay a model for
    quoting the sentence back in any structure at all, and the structure is
    still part of what is wanted.
    """
    return round(0.5 * schema_reward(completion) + 0.5 * grounding_reward(completion, text), 4)
