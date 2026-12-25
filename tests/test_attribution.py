import unittest

from slie_cpp.evaluation.attribution import line_result, loss_pattern


class AttributionTests(unittest.TestCase):
    def test_line_rules_preserve_exact_grades(self):
        target = (4, b" a")

        def score(pieces, finish=None, stopped=True):
            text = b"".join(pieces).split(b"\n")[0]
            ids = list(range(4, 4 + len(pieces)))
            return line_result((ids, pieces, finish, text, stopped), target, b" ab", 3)

        self.assertTrue(score([b" a", b"b\nmore"])["complete"])
        self.assertTrue(score([b" a", b"b", b""], "stop")["complete"])
        for result, reason in [
            (score([b" a", b"b \n"]), "outer_whitespace"),
            (score([b" a", b"c\n"]), "different_text"),
            (score([b" ab", b"\n"]), "token_mismatch"),
            (score([b" a", b"b", b""], "length", False), "unterminated"),
        ]:
            self.assertFalse(result["complete"])
            self.assertEqual(result["reason"], reason)

    def test_inconsistent_streams_fail(self):
        for stream in [
            ([1], [b"x"], None, b"x", True),
            ([1], [b"x\n"], None, b"y", True),
            ([1, 2], [b"x\n", b""], "stop", b"x", True),
            ([1], [b"x"], "length", b"x", False),
            ([1], [b"x"], "stop", b"x", True),
            ([1], [b"x\n"], None, b"x", False),
        ]:
            with self.assertRaises(ValueError):
                line_result(stream, (1, b"x"), b"x", 3)

    def test_conversion_is_not_counted_as_learned_loss(self):
        both = {"a": True, "b": True}
        self.assertEqual(
            loss_pattern(True, False, False, both), "conversion_already_failed"
        )
        self.assertEqual(loss_pattern(True, True, False, both), "joint_only")
        self.assertEqual(
            loss_pattern(True, True, False, dict(both, b=False)), "isolated:b"
        )
        self.assertIsNone(loss_pattern(False, True, False, both))
        self.assertIsNone(loss_pattern(True, False, True, both))
        with self.assertRaises(ValueError):
            loss_pattern(True, True, False, {"a": 1})
