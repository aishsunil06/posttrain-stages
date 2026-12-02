"""Tests for the dataset generator.

The generator's job is to make the task hard in one specific way: a model that
learns surface patterns should score well on schema validity and badly on
field accuracy. These tests check that the properties producing that gap are
actually present, since the experiment's conclusion depends on them.
"""

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from posttrain.data import (  # noqa: E402
    TEST_PERIODS,
    TEST_PRODUCTS,
    TRAIN_PERIODS,
    TRAIN_PRODUCTS,
    build,
    prompt_messages,
)


class SplitTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.train, cls.test = build(n_train=400, n_test=200, seed=3)

    def test_sizes(self):
        self.assertEqual(len(self.train), 400)
        self.assertEqual(len(self.test), 200)

    def test_vocabularies_are_disjoint(self):
        # A memorised product-to-label table must not transfer, or "accuracy"
        # on the test split would partly measure recall of the train split.
        self.assertEqual(set(TRAIN_PRODUCTS) & set(TEST_PRODUCTS), set())
        self.assertEqual(set(TRAIN_PERIODS) & set(TEST_PERIODS), set())
        self.assertEqual({r.product for r in self.train} & {r.product for r in self.test}, set())
        self.assertEqual({r.period for r in self.train} & {r.period for r in self.test}, set())

    def test_no_sentence_appears_twice(self):
        for split in (self.train, self.test):
            self.assertEqual(len(split), len({r.text for r in split}))

    def test_no_sentence_crosses_the_split(self):
        self.assertEqual({r.text for r in self.train} & {r.text for r in self.test}, set())

    def test_generation_is_deterministic(self):
        again, _ = build(n_train=400, n_test=200, seed=3)
        self.assertEqual([r.text for r in again], [r.text for r in self.train])


class DifficultyTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.train, cls.test = build(n_train=600, n_test=300, seed=5)

    def test_a_substantial_share_of_magnitudes_are_null(self):
        # If magnitude were always present, "emit a number" would be a correct
        # policy and the null case would never be tested.
        share = sum(r.magnitude is None for r in self.train) / len(self.train)
        self.assertGreater(share, 0.25)
        self.assertLess(share, 0.75)

    def test_distractor_numbers_are_present_and_not_the_answer(self):
        """Sentences with a magnitude also carry an unrelated number.

        This is what makes field accuracy harder than schema validity: both a
        right and a wrong integer produce a perfectly valid object.
        """
        import re
        with_mag = [r for r in self.train if r.magnitude is not None]
        self.assertGreater(len(with_mag), 50)

        with_distractor = 0
        for r in with_mag:
            numbers = [int(n) for n in re.findall(r"\d+", r.text)]
            self.assertIn(r.magnitude, numbers)
            if len([n for n in numbers if n != r.magnitude]) > 0:
                with_distractor += 1
        self.assertGreater(with_distractor / len(with_mag), 0.5)

    def test_flat_direction_never_carries_a_magnitude(self):
        # "Held steady, down 20%" would be a contradictory label.
        for r in self.train + self.test:
            if r.direction == "flat":
                self.assertIsNone(r.magnitude, r.text)

    def test_all_three_directions_appear(self):
        self.assertEqual({r.direction for r in self.train}, {"up", "down", "flat"})

    def test_target_json_round_trips(self):
        import json
        for r in self.train[:50]:
            self.assertEqual(json.loads(r.target_json()), r.target())


class PromptTests(unittest.TestCase):
    def test_prompt_is_a_two_turn_chat(self):
        msgs = prompt_messages("Demand for x rose 4% in Q1.")
        self.assertEqual([m["role"] for m in msgs], ["system", "user"])
        self.assertIn("magnitude", msgs[0]["content"])

    def test_prompt_carries_no_label(self):
        # The RL stage sees only this. A label leaking into the prompt would
        # make the "no labels" claim false.
        msgs = prompt_messages("Demand for oat milk fell 12% in Q3.")
        joined = " ".join(m["content"] for m in msgs)
        self.assertNotIn('"direction": "down"', joined)


if __name__ == "__main__":
    unittest.main()
