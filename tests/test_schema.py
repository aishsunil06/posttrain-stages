"""Tests for the reward and the metric.

Every number this repository reports is one of these two functions applied to
model output, so a quiet change in either would move every result without
anything failing. The reward in particular is the RL objective: if it can be
satisfied by something that is not the behaviour wanted, the experiment stops
measuring what it claims to.
"""

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from posttrain.schema import (  # noqa: E402
    Record,
    exact_object,
    extract_json,
    field_accuracy,
    field_scores,
    schema_reward,
)

REC = Record(text="Demand for oat milk fell 12% in Q3.", product="oat milk",
             direction="down", magnitude=12, period="Q3")
PERFECT = '{"product": "oat milk", "direction": "down", "magnitude": 12, "period": "Q3"}'


class ExtractionTests(unittest.TestCase):
    def test_bare_object(self):
        self.assertEqual(extract_json(PERFECT)["product"], "oat milk")

    def test_code_fence_is_stripped(self):
        self.assertIsNotNone(extract_json(f"```json\n{PERFECT}\n```"))

    def test_prose_around_the_object(self):
        self.assertIsNotNone(extract_json(f"Sure! Here it is: {PERFECT} Hope that helps."))

    def test_matching_brace_not_the_last_one(self):
        # Trailing chatter containing a brace must not swallow the object.
        got = extract_json(PERFECT + ' (note: see {other})')
        self.assertEqual(got["magnitude"], 12)

    def test_nested_object_survives(self):
        got = extract_json('{"product": "x", "meta": {"a": 1}, "direction": "up"}')
        self.assertEqual(got["meta"], {"a": 1})

    def test_unparseable_is_none(self):
        for bad in ("", "I cannot help with that", "{not json", "[1,2,3]"):
            self.assertIsNone(extract_json(bad), bad)


class RewardTests(unittest.TestCase):
    def test_perfect_shape_scores_one(self):
        self.assertEqual(schema_reward(PERFECT), 1.0)

    def test_nothing_parseable_scores_zero(self):
        self.assertEqual(schema_reward("I cannot help with that"), 0.0)

    def test_null_magnitude_is_valid(self):
        r = '{"product": "x", "direction": "flat", "magnitude": null, "period": "Q1"}'
        self.assertEqual(schema_reward(r), 1.0)

    def test_reward_is_partial_not_pass_fail(self):
        # Three fields right and one enum wrong must beat an empty object,
        # otherwise RL gets no gradient from near-misses.
        near = '{"product": "x", "direction": "sideways", "magnitude": 4, "period": "Q1"}'
        self.assertLess(schema_reward(near), 1.0)
        self.assertGreater(schema_reward(near), schema_reward("{}"))

    def test_extra_keys_are_penalised(self):
        extra = ('{"product": "x", "direction": "up", "magnitude": 4, "period": "Q1",'
                 ' "confidence": 0.9, "notes": "hi"}')
        self.assertLess(schema_reward(extra), 1.0)

    def test_reward_is_blind_to_whether_the_answer_is_right(self):
        """The property the whole experiment turns on.

        A completely wrong extraction, as long as it is well-shaped, earns the
        same reward as the correct one. Reinforcement learning on this signal
        therefore cannot distinguish them, and any accuracy it gains is a side
        effect rather than something it optimised for.
        """
        wrong = '{"product": "ceiling fans", "direction": "up", "magnitude": 99, "period": "Q9"}'
        self.assertEqual(schema_reward(wrong), schema_reward(PERFECT))
        self.assertEqual(field_accuracy(wrong, REC), 0.0)
        self.assertEqual(field_accuracy(PERFECT, REC), 1.0)

    def test_reward_never_leaves_the_unit_interval(self):
        for c in (PERFECT, "", "{}", "garbage", '{"a":1}' * 20):
            self.assertGreaterEqual(schema_reward(c), 0.0)
            self.assertLessEqual(schema_reward(c), 1.0)


class FieldScoreTests(unittest.TestCase):
    def test_all_fields_right(self):
        self.assertEqual(field_scores(PERFECT, REC), {
            "product": 1.0, "direction": 1.0, "magnitude": 1.0, "period": 1.0})
        self.assertEqual(exact_object(PERFECT, REC), 1.0)

    def test_distractor_number_is_marked_wrong(self):
        # The failure mode the dataset is built to expose: lifting the first
        # integer in the sentence instead of the percentage.
        c = '{"product": "oat milk", "direction": "down", "magnitude": 690, "period": "Q3"}'
        self.assertEqual(field_scores(c, REC)["magnitude"], 0.0)
        self.assertEqual(field_accuracy(c, REC), 0.75)
        self.assertEqual(exact_object(c, REC), 0.0)

    def test_case_and_whitespace_do_not_count_against_a_string_field(self):
        c = '{"product": " Oat Milk ", "direction": "down", "magnitude": 12, "period": "q3"}'
        self.assertEqual(exact_object(c, REC), 1.0)

    def test_magnitude_as_a_string_is_wrong(self):
        c = '{"product": "oat milk", "direction": "down", "magnitude": "12", "period": "Q3"}'
        self.assertEqual(field_scores(c, REC)["magnitude"], 0.0)

    def test_booleans_are_not_integers(self):
        c = '{"product": "oat milk", "direction": "down", "magnitude": true, "period": "Q3"}'
        self.assertEqual(field_scores(c, REC)["magnitude"], 0.0)

    def test_null_matches_only_a_null_target(self):
        null_rec = Record(text="t", product="x", direction="flat", magnitude=None, period="Q1")
        self.assertEqual(
            field_scores('{"product":"x","direction":"flat","magnitude":null,"period":"Q1"}',
                         null_rec)["magnitude"], 1.0)
        self.assertEqual(
            field_scores('{"product":"x","direction":"flat","magnitude":0,"period":"Q1"}',
                         null_rec)["magnitude"], 0.0)

    def test_unparseable_output_scores_zero_everywhere(self):
        self.assertEqual(field_accuracy("sorry!", REC), 0.0)


if __name__ == "__main__":
    unittest.main()


class GroundingRewardTests(unittest.TestCase):
    """The second reward exists because the first one has no room left in it.

    These tests pin the property that justifies it: grounding separates
    answers that schema validity cannot tell apart.
    """

    SENTENCE = "Across 690 stores, running shoes jumped 5% over Q2."
    RIGHT = '{"product": "running shoes", "direction": "up", "magnitude": 5, "period": "Q2"}'
    DISTRACTOR = ('{"product": "running shoes", "direction": "up", '
                  '"magnitude": 690, "period": "Q2"}')

    def test_a_grounded_answer_scores_full_marks(self):
        from posttrain.schema import grounding_reward
        self.assertEqual(grounding_reward(self.RIGHT, self.SENTENCE), 1.0)

    def test_it_separates_what_schema_validity_cannot(self):
        from posttrain.schema import grounding_reward
        # Both are perfectly shaped objects, so the schema reward is blind here.
        self.assertEqual(schema_reward(self.RIGHT), schema_reward(self.DISTRACTOR))
        self.assertGreater(
            grounding_reward(self.RIGHT, self.SENTENCE),
            grounding_reward(self.DISTRACTOR, self.SENTENCE))

    def test_the_distractor_is_rejected_because_it_carries_no_percent_sign(self):
        from posttrain.schema import grounding_reward
        # 690 is in the sentence, but "690 stores" is not a percentage.
        self.assertLess(grounding_reward(self.DISTRACTOR, self.SENTENCE), 1.0)

    def test_a_product_not_in_the_sentence_is_not_grounded(self):
        from posttrain.schema import grounding_reward
        invented = ('{"product": "ceiling fans", "direction": "up", '
                    '"magnitude": 5, "period": "Q2"}')
        self.assertLess(grounding_reward(invented, self.SENTENCE),
                        grounding_reward(self.RIGHT, self.SENTENCE))

    def test_direction_must_match_a_word_actually_present(self):
        from posttrain.schema import grounding_reward
        wrong = ('{"product": "running shoes", "direction": "down", '
                 '"magnitude": 5, "period": "Q2"}')
        self.assertLess(grounding_reward(wrong, self.SENTENCE), 1.0)

    def test_null_magnitude_is_right_when_no_percentage_is_written(self):
        from posttrain.schema import grounding_reward
        s = "Nothing dramatic in Q4, but wool socks held steady."
        good = ('{"product": "wool socks", "direction": "flat", '
                '"magnitude": null, "period": "Q4"}')
        invented = ('{"product": "wool socks", "direction": "flat", '
                    '"magnitude": 12, "period": "Q4"}')
        self.assertEqual(grounding_reward(good, s), 1.0)
        self.assertLess(grounding_reward(invented, s), 1.0)

    def test_unparseable_output_scores_zero(self):
        from posttrain.schema import grounding_reward
        self.assertEqual(grounding_reward("sorry, no", self.SENTENCE), 0.0)

    def test_combined_reward_keeps_both_terms(self):
        from posttrain.schema import combined_reward
        # Quoting the sentence back without the required shape must not score
        # as well as doing both.
        self.assertEqual(combined_reward(self.RIGHT, self.SENTENCE), 1.0)
        self.assertLess(combined_reward(self.DISTRACTOR, self.SENTENCE), 1.0)
        self.assertGreater(combined_reward(self.DISTRACTOR, self.SENTENCE),
                           combined_reward("nothing useful", self.SENTENCE))

    def test_grounding_reward_stays_in_the_unit_interval(self):
        from posttrain.schema import combined_reward, grounding_reward
        for c in (self.RIGHT, self.DISTRACTOR, "", "{}", "junk"):
            for fn in (grounding_reward, combined_reward):
                self.assertGreaterEqual(fn(c, self.SENTENCE), 0.0)
                self.assertLessEqual(fn(c, self.SENTENCE), 1.0)
