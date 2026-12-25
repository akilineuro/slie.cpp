import unittest
from copy import deepcopy

from experiments.audit_constants import audit, transfer_audit
from experiments.constant_trial import BASE, TRAIN, HELD, VALUES, NAME, evaluate, parse_number
from experiments.constant_transfer import CONFIRM, LESSONS, examples


def record(value, previous, target=None):
    answers = [f" {value}."]*(len(TRAIN)+len(HELD)) + ["811.", "452.", "376.", "923."]
    return dict(seconds=1, answers=answers, **evaluate(answers, value if target is None else target, previous))


def trial():
    rows = []
    for i, v in enumerate(VALUES):
        fit = dict(parent_id=BASE if not i else str(i)*64, adapter_id=str(i+1)*64,
                   examples=2, initial_nll=2, training_nll=1)
        results = {name:record(v if name != "frozen" else 0, VALUES[:i], v)
                   for name in ("frozen", "trained", "combined", "retrieval")}
        if i:
            results.update(prior=record(VALUES[i-1], VALUES[:i], v), prior_retrieval=record(v, VALUES[:i]))
        rows.append(dict(revision=i+1, value=v, fit=fit, results=results,
                         stats=dict(active=0, reserved=0, queued=0)))
    return rows


class ConstantTrial(unittest.TestCase):
    def test_numbers(self):
        for text in (" 137.\n", "137, for", "137 ", "137;"):
            self.assertEqual(parse_number(text), 137)
        for text in ("137", "137.2", "137,000", "137x", "-137.", "value 137.", " 137e3", "\n137."):
            self.assertIsNone(parse_number(text))

    def test_aggregation(self):
        result = audit(trial())
        self.assertEqual(result["retrieval"]["held"], 18)
        self.assertEqual(result["prior"]["stale"], 12)
        self.assertEqual(result["prior"]["wrong_number"], 12)
        self.assertEqual(result["prior"]["controls"], 8)

    def test_reject_malformed_runs(self):
        for field, key, value in (("stats","reserved",1), ("fit","parent_id",BASE),
                                   ("fit","training_nll","nan")):
            rows = trial()
            rows[1][field][key] = value
            with self.assertRaises(ValueError):
                audit(rows)
        for change in ("missing","scores","drift","incomplete"):
            rows = trial()
            results = rows[2]["results"]
            if change == "missing":
                del results["prior"]
            elif change == "scores":
                results["combined"]["held"] = 0
            elif change == "drift":
                results["prior"]["answers"][0] = "bad"
            else:
                rows.pop()
            with self.assertRaises(ValueError):
                audit(rows)

    def test_disjoint_lessons_and_confirmation(self):
        self.assertFalse(set(TRAIN) & set(HELD))
        self.assertFalse({n for n, _ in LESSONS} & ({NAME} | {n for n, _ in CONFIRM}))
        self.assertFalse({v for _, v in examples()} & (set(VALUES) | {v for _, v in CONFIRM}))
        rows = trial()
        other = [dict(fit=dict(rows[0]["fit"], examples=8))]
        for bank, cases in (("development", [(NAME, v) for v in VALUES]), ("confirmation", CONFIRM)):
            for key, value in cases:
                for condition in ("retrieval", "transfer"):
                    other.append(dict(record(value, []), bank=bank, name=key, value=value, condition=condition))
        self.assertEqual(transfer_audit(other, rows)["confirmation_transfer"]["held"], 18)
        for key in ("bank","condition","name","value"):
            bad = deepcopy(other)
            bad[-1][key] = "wrong"
            with self.assertRaises(ValueError):
                transfer_audit(bad, rows)
