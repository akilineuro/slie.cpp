from copy import deepcopy
import unittest

from experiments.mixed_pages import compare


class MixedPagesTests(unittest.TestCase):
    def setUp(self):
        self.rows = [dict(arm=arm, samples=[
            dict(length=n,ms=n/10,gpu_ms=1,commands=3 if arm=="original" else 2,digest=str(n))
            for n in (20,64)]) for arm in ("original","joined","joined","original")]

    def test_command_savings(self):
        result = compare(self.rows,[20,64],2)
        self.assertEqual(result["original"]["commands"],6)
        self.assertEqual(result["joined"]["commands"],4)
        self.assertAlmostEqual(result["joined"]["ms"],8.4)

    def test_invalid_replay(self):
        for key,bad in (("digest","wrong"),("commands",3),("length",21),
                        ("ms",float("nan")),("gpu_ms",0)):
            with self.subTest(key=key),self.assertRaises(ValueError):
                changed = deepcopy(self.rows)
                changed[2]["samples"][0][key] = bad
                compare(changed,[20,64],2)
        with self.assertRaises(ValueError):
            compare(self.rows[:-1],[20,64],2)
        with self.assertRaises(ValueError):
            compare(self.rows[::-1][1:]+self.rows[:1],[20,64],2)
