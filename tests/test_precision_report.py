import unittest
from itertools import product

from experiments.precision_report import (
    cases,
    loss_patterns,
    outcome,
    summarize,
    validate,
)


def fixture():
    groups = {"repair": [True] * 8, "retention": [True] * 20, "held_out": [True] * 12}
    row = {"model": "candidate", "protocol": "frozen"}
    for mode in ("q8", "float"):
        row[mode] = {
            key: {
                context: {k: v[:] for k, v in groups.items()}
                for context in ("plain", "catalog")
            }
            for key in ("first", "complete")
        }
        row[mode + "_tokens"] = {
            tag: [[7, 8, 9] for _ in range(40)] for tag in ("plain", "cached", "header")
        }
    return row


class PrecisionReport(unittest.TestCase):
    def test_conditional_losses(self):
        for qb, fb, qe, fe in product((False, True), repeat=4):
            result = outcome(qb, fb, qe, fe)
            self.assertEqual(result == "both_loss", qb and fb and not qe and not fe)
            self.assertEqual(result == "q8_only_loss", qb and fb and not qe and fe)
            self.assertEqual(result == "float_only_loss", qb and fb and qe and not fe)
            self.assertEqual(result == "q8_only_baseline", qb and not fb and not qe)
            self.assertEqual(result == "float_only_baseline", fb and not qb and not fe)
            self.assertEqual(
                result == "neither_loss", (qe or not qb) and (fe or not fb)
            )
        with self.assertRaises(ValueError):
            outcome(True, 1, False, False)

    def test_second_token_and_context(self):
        base, row = fixture(), fixture()
        row["float"]["complete"]["catalog"]["held_out"][0] = False
        with self.assertRaises(ValueError):
            list(cases(base, row, "complete"))
        for tag in ("cached", "header"):
            row["float_tokens"][tag][28] = [7, 2, 9]
        validate(row, base["q8"], "candidate", "frozen")
        data = list(cases(base, row, "complete"))
        losses = [r for r in data if r["category"] != "neither_loss"]
        self.assertEqual(len(losses), 1)
        self.assertEqual(losses[0]["float_divergence"], 2)
        self.assertEqual(losses[0]["context"], "catalog")
        self.assertEqual(summarize(data)["q8_losses"], 0)
        self.assertEqual(summarize(data)["float_losses"], 1)
        self.assertEqual(summarize(cases(base, row, "first"))["neither_loss"], 80)

    def test_shared_selection_separates_contexts(self):
        records = [
            {
                "arm": arm,
                "group": "repair",
                "index": 0,
                "context": tag,
                "category": "both_loss",
            }
            for arm in "abc"
            for tag in ("plain", "catalog")
        ]
        results = loss_patterns(
            records, {"repair": ["+"]}, {"a": "m", "b": "m", "c": "n"}
        )
        self.assertEqual(sorted(r["occurrences"] for r in results), [1, 1, 2, 2])

    def test_invalid_replay(self):
        for key, bad in (("protocol", "stale"), ("model", "wrong"), ("q8", {})):
            row = fixture()
            row[key] = bad
            with self.assertRaises(ValueError):
                validate(row, fixture()["q8"], "candidate", "frozen")
        for tag, bad in (
            ("cached", [1]),
            ("plain", []),
            ("plain", [1, 2, 3, 4]),
            ("plain", [True]),
            ("plain", [151936]),
        ):
            row = fixture()
            row["float_tokens"][tag][0] = bad
            with self.assertRaises(ValueError):
                validate(row, fixture()["q8"], "candidate", "frozen")
