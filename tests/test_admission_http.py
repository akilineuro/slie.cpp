from copy import deepcopy
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"experiments"))
from audit_admission_http import account


class AdmissionAccounting(unittest.TestCase):
    def setUp(self):
        self.plan = dict(total=4, rate=16, first_ms=500, completion_ms=2000)
        error = {"error": dict(type="rate_limit_error", message="request queue full",
                               param=None, code=None)}
        def success(first, end):
            return dict(status=200, sent=2, chunks=[[first, "a"]], end=end)
        self.data = dict(clients=[success(500000000, 2000000000),
                                  dict(status=429, sent=2, end=10, error=error),
                                  success(500000001, 1500000000),
                                  success(300000000, 2000000001)],
                         requests=[[0, 9], [2, 9], [3, 9]],
                         connections={str(i): [0, None, None, 6] for i in range(4)},
                         metrics=dict(accepted=3, rejected=1, rejected_dispatch=1,
                                      rejected_other=0, rejected_queue=0, rejected_pending=0))

    def test_offered_denominator_and_boundaries(self):
        ids, stats = account(self.data, self.plan)
        self.assertEqual(ids, [0, 2, 3])
        self.assertEqual([stats[k] for k in ("offered", "refused", "first_ok", "complete_ok", "both")],
                         [4, 1, 2, 2, 1])

    def test_invalid_trace(self):
        for mutation in (
            lambda d: d["metrics"].update(rejected=0),
            lambda d: d["metrics"].update(rejected_queue=1),
            lambda d: d["requests"].append([1, 9]),
            lambda d: d["requests"].append([0, 9]),
            lambda d: d["clients"][1].update(status=503),
            lambda d: d["clients"][1].update(chunks=[]),
            lambda d: d["clients"][1].update(error={}),
            lambda d: d["connections"].update({"2": [0, 5, 4, 6]}),
            lambda d: d["clients"].pop(),
        ):
            data = deepcopy(self.data)
            mutation(data)
            with self.assertRaises(RuntimeError):
                account(data, self.plan)
