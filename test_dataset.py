import unittest
from dataclasses import replace

from dataset import Example, parse, signature


class MapTests(unittest.TestCase):
    def setUp(self):
        self.item = Example(("The a is east of the b.", "The c is north of the b."),
                            "How do you go from the a to the c?", "w,n", (1, 2))

    def test_invariance(self):
        other = Example(("The y is south of the z.", "The y is west of the x."),
                        "How do you go from the x to the z?", "", ())
        self.assertEqual(signature(self.item), signature(other))

    def test_direction_and_endpoint(self):
        changed = replace(self.item, facts=(self.item.facts[0], "The c is south of the b."))
        self.assertNotEqual(signature(self.item), signature(changed))
        self.assertEqual(signature(self.item, False), signature(changed, False))
        closer = replace(self.item, question=self.item.question.replace("the c", "the b"))
        self.assertNotEqual(signature(self.item, False), signature(closer, False))

    def test_parse(self):
        lines = ["1 " + self.item.facts[0], "2 " + self.item.facts[1],
                 "3 " + self.item.question + "\tw,n\t1 2"]
        self.assertEqual(list(parse(lines * 2)), [self.item, self.item])
        with self.assertRaises(ValueError):
            list(parse(lines[:1]))


if __name__ == "__main__":
    unittest.main()
