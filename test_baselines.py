import unittest
from dataclasses import replace

from baselines import evaluate, memory, orbit, symmetries, transform
from dataset import Example


class RetrievalTests(unittest.TestCase):
    def setUp(self):
        self.x = Example(("The a is east of the b.", "The c is north of the b."),
                         "How do you go from the a to the c?", "w,n", (1, 2))

    def test_group(self):
        maps = list(symmetries())
        self.assertEqual(len({tuple(m.values()) for m in maps}), 8)
        for mapping in maps:
            self.assertEqual(orbit(self.x), orbit(transform(self.x, mapping)))

    def test_rotated_answer(self):
        rotated = Example(("The a is south of the b.", "The c is east of the b."),
                          self.x.question, "n,e", ())
        scores = evaluate([self.x], [rotated])["unseen"]
        self.assertEqual(scores["lookup"]["correct"], 0)
        self.assertEqual(scores["lookup_d4"]["correct"], 1)

    def test_reject_conflicting_training_labels(self):
        with self.assertRaises(ValueError):
            memory([self.x, replace(self.x, answer="s,w")])

    def test_no_match(self):
        straight = replace(self.x, facts=(self.x.facts[0], "The c is west of the b."),
                           answer="w,w")
        scores = evaluate([self.x], [straight])["all"]
        self.assertEqual(scores["d4_hits"], 0)
        self.assertEqual(scores["lookup_d4"], scores["majority"])
