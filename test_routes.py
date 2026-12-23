import unittest
from dataclasses import replace

from dataset import Example
from length_transfer import questions
from route_model import fit, path, supervision


class RouteTests(unittest.TestCase):
    def setUp(self):
        self.facts = tuple(f"The {a} is dax of the {b}." for a, b in zip("bcdef", "abcde"))
        self.question = "How do you go from the a to the c?"
        self.row = Example(self.facts, self.question, "x,x", ())
        self.reverse = Example(self.facts, "How do you go from the c to the a?", "y,y", ())

    def test_learns_arbitrary_labels_and_composes(self):
        for mode in ("mlp", "vote"):
            predict = fit([self.row, self.reverse], mode)
            self.assertEqual(predict(self.facts[::-1], "How do you go from the a to the f?"),
                             "x,x,x,x,x")
            self.assertEqual(predict(self.facts, self.reverse.question), "y,y")

    def test_unknown(self):
        self.assertEqual(fit([self.row])(self.facts, self.reverse.question), "?,?")

    def test_bad_alignment(self):
        with self.assertRaises(ValueError):
            supervision([replace(self.row, answer="x")])

    def test_unreachable(self):
        with self.assertRaises(ValueError):
            path(self.facts[:1], self.question)

    def test_long_oracle(self):
        facts = tuple(f.replace("dax", "east") for f in self.facts)
        rows = list(questions(facts))
        self.assertEqual(len(rows), 12)
        self.assertEqual({x.answer for x in rows if x.answer.count(",") == 4},
                         {"e,e,e,e,e", "w,w,w,w,w"})
