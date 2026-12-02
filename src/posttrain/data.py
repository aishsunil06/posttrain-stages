"""Synthetic demand-signal sentences with known labels.

Synthetic, because the experiment needs ground truth for every example and a
generator whose difficulty can be controlled. The controls that matter:

* **Distractor numbers.** Most sentences carry a number that is not the
  magnitude -- a price, a store count, a year. A model that learns "emit the
  first integer" scores well on schema validity and badly on field accuracy,
  which is exactly the gap this repository measures.
* **Null magnitudes.** A third of sentences state a direction with no figure.
  ``magnitude`` must then be ``null``, not invented.
* **Disjoint vocabulary.** Test products and periods are drawn from pools the
  training split never shows, so a memorised lookup table does not transfer.
"""

from __future__ import annotations

import json
import random
from pathlib import Path

from .schema import Record

TRAIN_PRODUCTS = [
    "oat milk", "running shoes", "patio heaters", "noise-cancelling headphones",
    "electric kettles", "yoga mats", "cold brew concentrate", "wireless keyboards",
    "hiking backpacks", "air fryers", "desk lamps", "protein bars",
    "sunscreen", "board games", "espresso machines", "winter tyres",
    "dog food", "standing desks", "bike helmets", "houseplants",
]
TEST_PRODUCTS = [
    "ceiling fans", "reusable bottles", "mechanical pencils", "camping stoves",
    "wool socks", "robot vacuums", "sparkling water", "tennis rackets",
]
TRAIN_PERIODS = ["Q1", "Q2", "March", "the summer", "last month", "the holidays", "H1", "week 12"]
TEST_PERIODS = ["Q4", "November", "the spring", "the long weekend"]

UP = ["climbed", "rose", "picked up", "grew", "accelerated", "jumped"]
DOWN = ["slipped", "fell", "dropped", "softened", "declined", "cooled"]
FLAT = ["held steady", "was unchanged", "stayed level", "tracked flat"]

# Each template takes {p} product, {v} verb, {t} period, {m} magnitude, {d} distractor.
WITH_MAGNITUDE = [
    "Demand for {p} {v} {m}% in {t}.",
    "Across {d} stores, {p} {v} {m}% over {t}.",
    "{p}: units {v} {m}% in {t}, against a {d}-dollar average basket.",
    "We saw {p} {v} by {m}% during {t}; the {d} promotional "
    "emails went out on schedule.",
    "In {t}, {p} {v} {m}% while footfall held at {d} thousand.",
    "Reporting for {t}: {p} {v} {m}%. Inventory sat at {d} units.",
]
WITHOUT_MAGNITUDE = [
    "Demand for {p} {v} in {t}.",
    "Over {t}, {p} {v} across all {d} regions.",
    "{p} {v} in {t}; the team shipped {d} new listings "
    "the same week.",
    "Nothing dramatic in {t}, but {p} {v}.",
    "{p} {v} through {t}, with {d} suppliers reporting.",
]


def _make(rng: random.Random, products: list[str], periods: list[str]) -> Record:
    product = rng.choice(products)
    period = rng.choice(periods)
    direction = rng.choice(["up", "down", "flat"])
    verb = rng.choice({"up": UP, "down": DOWN, "flat": FLAT}[direction])

    # Flat movements rarely carry a percentage; it would contradict the direction.
    has_mag = direction != "flat" and rng.random() < 0.72
    distractor = rng.choice([rng.randint(3, 99), rng.randint(100, 900)])

    if has_mag:
        magnitude = rng.randint(2, 48)
        # Keep the distractor distinguishable from the magnitude, otherwise the
        # example is ambiguous and a wrong answer is not really wrong.
        while distractor == magnitude:
            distractor = rng.randint(3, 99)
        text = rng.choice(WITH_MAGNITUDE).format(
            p=product, v=verb, t=period, m=magnitude, d=distractor
        )
    else:
        magnitude = None
        text = rng.choice(WITHOUT_MAGNITUDE).format(p=product, v=verb, t=period, d=distractor)

    return Record(text=text, product=product, direction=direction,
                  magnitude=magnitude, period=period)


def build(n_train: int = 600, n_test: int = 200,
          seed: int = 7) -> tuple[list[Record], list[Record]]:
    """Training and test splits over disjoint product and period vocabularies."""
    rng = random.Random(seed)
    train, seen = [], set()
    while len(train) < n_train:
        r = _make(rng, TRAIN_PRODUCTS, TRAIN_PERIODS)
        if r.text in seen:
            continue
        seen.add(r.text)
        train.append(r)

    test, seen_t = [], set()
    while len(test) < n_test:
        r = _make(rng, TEST_PRODUCTS, TEST_PERIODS)
        if r.text in seen_t:
            continue
        seen_t.add(r.text)
        test.append(r)
    return train, test


def save(records: list[Record], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as fh:
        for r in records:
            fh.write(json.dumps(r.__dict__) + "\n")


def load(path: Path) -> list[Record]:
    with path.open() as fh:
        return [Record(**json.loads(line)) for line in fh if line.strip()]


INSTRUCTION = (
    "Extract the demand signal from the sentence as a JSON object with exactly these keys: "
    '"product" (string), "direction" (one of "up", "down", "flat"), '
    '"magnitude" (integer percent, or null if the sentence gives no percentage), '
    '"period" (string). Reply with the JSON object and nothing else.'
)


def prompt_messages(text: str) -> list[dict]:
    return [
        {"role": "system", "content": INSTRUCTION},
        {"role": "user", "content": text},
    ]


if __name__ == "__main__":
    tr, te = build()
    save(tr, Path("data/train.jsonl"))
    save(te, Path("data/test.jsonl"))
    print(f"train={len(tr)} test={len(te)}")
    for r in tr[:3]:
        print(" ", r.text, "->", r.target_json())
    print("  magnitude null rate (train):", sum(r.magnitude is None for r in tr) / len(tr))
