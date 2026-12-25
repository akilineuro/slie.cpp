import unittest

from experiments.check_generated_scores import differences


class GeneratedScores(unittest.TestCase):
    def test_backend_tolerance(self):
        a = "1 base 3 11 42 0.25"
        b = "1 base 3 11 42 0.251"
        result = differences([a,a],[a,b])
        self.assertEqual(result["scores"],2)
        self.assertAlmostEqual(result["mean_error"],.0005)
        self.assertAlmostEqual(result["max_error"],.001)

    def test_misalignment_and_invalid_scores(self):
        ref = "0 base 5 19 11 0.5"
        for row in ["1 base 5 19 11 0.5","0 child 5 19 11 0.5",
                    "0 base 5 19 10 0.5","0 base 5 19 11 nan",
                    "0 base 5 19 11 0.51","0 base 5 19 11 -1",ref+" extra"]:
            with self.subTest(row=row),self.assertRaises(ValueError):
                differences([ref],[row])
        with self.assertRaises(ValueError):
            differences([ref],[])
