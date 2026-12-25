import unittest
from experiments.repair import check


class RepairTest(unittest.TestCase):
    def test_allowed(self):
        self.assertTrue(check("```python\ndef add(a,b): return b+a\n```"))

    def test_rejected(self):
        for text in ("oops!", "def add(a,b): return a-b",
                     "def add(a,b): return a+b\nprint(1)", "def add(a,b): return sum([a,b])"):
            self.assertFalse(check(text))
