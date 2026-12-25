import copy
import unittest

from experiments.audit_disconnect import compare


class DisconnectAudit(unittest.TestCase):
    def setUp(self):
        row = dict(cleanup_ms=2,first_ms=1,last_ms=4,offered_to_last_ms=5)
        case = dict(active=2,waiting=8,survivors=3,backend="cpu",digest="a"*64,
                    samples=[row],median=row.copy())
        self.runs = [copy.deepcopy(case) for _ in range(4)]

    def test_joint_result(self):
        self.runs[3]["samples"][0]["last_ms"] = self.runs[3]["median"]["last_ms"] = 5
        result = compare("cpu",self.runs)
        self.assertEqual(result["bursts_per_arm"],2)
        self.assertEqual(result["medians"]["before"]["last_ms"],4.5)
        self.assertEqual(result["medians"]["after"]["last_ms"],4)

    def test_invalid_reports(self):
        for changes in [dict(backend="metal"),dict(digest="b"*64),dict(waiting=2),
                        dict(samples=[]),dict(median={})]:
            with self.assertRaises(ValueError):
                compare("cpu", [dict(self.runs[0],**changes),*self.runs[1:]])
        with self.assertRaises(ValueError):
            compare("cpu",self.runs[:-1])
        for value in (0,False,float("nan"),float("inf"),6):
            self.runs[0]["samples"][0]["first_ms"] = self.runs[0]["median"]["first_ms"] = value
            with self.assertRaises(ValueError):
                compare("cpu",self.runs)
