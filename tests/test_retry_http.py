from copy import deepcopy
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"experiments"))
from audit_retry_http import deadlines, reconcile, delay_ns


class RetryAudit(unittest.TestCase):
    def setUp(self):
        self.plan = dict(first_ms=500, completion_ms=2000, long_ms=5000, rate=14)
        error = dict(error=dict(type="rate_limit_error", message="request queue full", param=None, code=None))
        first = dict(upload=[0, 1, 3, 4], status=429, error=error, elapsed=10, retry=delay_ns(0)+10)
        self.data = dict(retry=True, attempts={"0": first}, metrics=dict(rejected=1, rejected_dispatch=1),
                         connections={"0": [0, None, None, 7], "1": [0, None, None, 5]},
                         clients=[dict(status=200, sent=2, chunks=[[500000000]], end=5000000000),
                                  dict(status=200, sent=2, chunks=[[300000000]], end=2000000001)])

    def test_retry_preserves_original_clock(self):
        logical = reconcile(self.data)
        self.assertEqual(logical["clients"][0]["sent"], 2)
        self.assertEqual(logical["connections"]["0"][-1], delay_ns(0)+17)
        self.assertEqual(logical["metrics"]["rejected"], 0)
        self.assertEqual(self.data["metrics"]["rejected"], 1)
        result = deadlines(self.data, self.plan)
        self.assertEqual(result["long"]["retry_timely"], 1)
        self.assertEqual(result["short"]["timely"], 0)
        self.data["clients"][0]["chunks"][0][0] += 1
        result = deadlines(self.data, self.plan)
        self.assertEqual(result["long"]["recovered"], 1)
        self.assertEqual(result["long"]["retry_timely"], 0)

    def test_second_refusal(self):
        self.data["clients"][0] = dict(status=429)
        self.data["metrics"].update(rejected=2, rejected_dispatch=2)
        self.assertEqual(reconcile(self.data)["metrics"]["rejected"], 1)
        self.assertEqual(deadlines(self.data, self.plan)["long"]["recovered"], 0)

    def test_invalid_retry(self):
        for mutate in (
            lambda d: d.update(retry=False),
            lambda d: d["attempts"]["0"].update(status=500),
            lambda d: d["attempts"]["0"].update(retry=delay_ns(0)),
            lambda d: d["attempts"]["0"].update(upload=[0, 2, 1, 3]),
            lambda d: d["attempts"]["0"].update(error={}),
            lambda d: d["metrics"].update(rejected_dispatch=2),
            lambda d: d["clients"][1].update(status=429),
            lambda d: d["connections"].update({"0": [0, None, None, -2]}),
        ):
            data = deepcopy(self.data)
            mutate(data)
            with self.assertRaises(RuntimeError):
                reconcile(data)

    def test_matched_offers(self):
        from audit_retry_http import paired
        base = deepcopy(self.data)
        base.update(retry=False, attempts={})
        base["clients"][0] = dict(status=429)
        base["clients"][1]["end"] -= 1
        self.assertEqual(paired(base, self.data, self.plan),
                         dict(retained=0, lost=1, gained_initial=0, gained_retry=1, neither=0))
