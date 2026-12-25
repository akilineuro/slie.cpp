import unittest
from importlib.util import find_spec

from slie_cpp.subject_states import compare, endpoint, movement, summarize


class StateTests(unittest.TestCase):
    def test_endpoint(self):
        pieces = {1: b" X", 2: b"YZ", 3: b"!", 4: b"YZ!", 5: b" XYZ"}
        self.assertEqual(endpoint(b" XYZ!", b"XYZ", [1, 2, 3], pieces), 1)
        for text, ids in [
            (b" XYZ!", [1, 4]),
            (b" XYZ XYZ", [1, 2, 1, 2]),
            (b" XYZ", [5]),
            (b" W", [1]),
        ]:
            with self.assertRaises(ValueError):
                endpoint(text, b"XYZ", ids, pieces)

    def test_ties(self):
        scores = [
            {
                "within_query": 1e-8,
                "against_reference": -1.0,
                "pair_changes": [1.0, 0.0],
            }
        ]
        result = summarize(scores)
        self.assertEqual(result["within_query"]["ties"], 1)
        self.assertEqual(result["against_reference"]["wins"], 0)
        self.assertEqual(result["pair_changes"]["ties"], 1)


@unittest.skipUnless(find_spec("numpy"), "requires NumPy")
class NumericTests(unittest.TestCase):
    def test_embedding_is_tied(self):
        x = [[0.0, 1.0]] * 4
        self.assertEqual(summarize(compare(x, x))["within_query"]["ties"], 4)

    def test_query_rivals_and_template_rivals(self):
        a = [[1, 0, 0], [0, 1, 0]]
        b = [[1, 0, 2], [0, 1, 2]]
        self.assertEqual(summarize(compare(a, b))["within_query"]["wins"], 2)
        self.assertEqual(summarize(compare(a, b[::-1]))["within_query"]["wins"], 0)
        near = [[1, 0.1, 0], [1, -0.1, 0]]
        shifted = [[1, 0.1, 3], [1, -0.1, 3]]
        results = summarize(compare(near, shifted))
        self.assertEqual(results["within_query"]["wins"], 2)
        self.assertEqual(results["against_reference"]["wins"], 0)
        with self.assertRaises(ValueError):
            compare(a, [[0, 0, 0]] * 2)

    def test_offset_invariance(self):
        a, b = [1, 2, 4], [3, 0, 1]
        self.assertAlmostEqual(movement(a, b, [4, 1, 2])["distance_ratio"], 0)
        self.assertAlmostEqual(movement(a, b, [2, 3, 5])["projection"], 0)
        with self.assertRaises(ValueError):
            movement(a, [2, 3, 5], a)
