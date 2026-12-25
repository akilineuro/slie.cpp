import unittest

from slie_cpp.evaluation.verified_changes import LineEvidence, classify


def line(token, text):
    return ((token,), (text + b"\n",), None, True)


class VerifiedChanges(unittest.TestCase):
    def setUp(self):
        self.key = LineEvidence(b"OK", b"OK", True)
        self.good = line(1, b" OK ")
        self.bad = line(2, b"NO")

    def grade(self, a, b):
        return classify(a, b, self.key, limit=2)

    def test_direction_and_non_improvements(self):
        for a, b, label in (
            (self.good, self.bad, "loss"),
            (self.bad, self.good, "gain"),
            (self.bad, line(3, b"OTHER"), "both_incorrect"),
            (self.good, line(4, b"OK"), "kept"),
        ):
            self.assertEqual(
                self.grade(a, b), {"position": 0, "outcome": label, "reason": None}
            )
        self.assertIsNone(self.grade(self.good, self.good)["position"])

    def test_do_not_credit_explanations_or_case_changes(self):
        for text in (b"OK because", b"ok", b"OK\t"):
            self.assertEqual(self.grade(self.good, line(3, text))["outcome"], "loss")

    def test_unknown_evidence_is_never_a_vote(self):
        for key, reason in (
            (LineEvidence(b"OK", b"OK", False), "ambiguous"),
            (LineEvidence(None, None, True), "missing"),
            (LineEvidence(b"OK", None, True), "missing"),
            (LineEvidence(b"OK", b"NO", True), "disagreement"),
        ):
            result = classify(self.good, self.bad, key, limit=2)
            self.assertEqual(
                result, {"position": 0, "outcome": "unknown", "reason": reason}
            )

    def test_truncated_even_if_bytes_match(self):
        partial = ((4, 5), (b"O", b"K"), "length", False)
        for a, b in ((partial, self.bad), (self.bad, partial), (partial, partial)):
            self.assertEqual(self.grade(a, b)["reason"], "incomplete")

    def test_inconsistent_capture_rejected(self):
        with self.assertRaises(ValueError):
            self.grade(self.good, line(1, b"other"))
        with self.assertRaises(ValueError):
            self.grade(self.good, ((5,), (b"OK",), None, True))

    def test_later_change_after_shared_first_token(self):
        a = ((3, 4), (b"O", b"K\n"), "length", True)
        b = ((3, 5), (b"O", b"P\n"), "length", True)
        self.assertEqual(
            self.grade(a, b), {"position": 1, "outcome": "loss", "reason": None}
        )

    def test_reject_invalid_keys(self):
        for k in (b"", b"x\n", b" x", True, "OK"):
            with self.assertRaises(ValueError):
                LineEvidence(k, b"OK", True)
