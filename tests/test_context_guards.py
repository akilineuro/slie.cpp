"""Synthetic approval and evidence checks without model access."""
import unittest

from experiments.context_guards import examples, verdict
from experiments.context_guard_review import check_extension, contrasts


class ContextGuards(unittest.TestCase):
    def test_bit_cases_and_witnesses(self):
        train, unseen = examples()
        self.assertEqual(len({p for p,_ in train + unseen}), 16)
        for split in (train, unseen):
            self.assertEqual(len(split),8)
            for even, odd in zip(split[::2], split[1::2], strict=True):
                self.assertEqual(even[0].splitlines()[0], odd[0].splitlines()[0])
                self.assertEqual((even[1],odd[1]), (" & b", " | b"))
            for _, key in split:
                self.assertEqual(verdict(key,key.encode()+b"\n").status, "equivalent")
                wrong = verdict(key,b" ^ b\n")
                self.assertEqual(wrong.status,"wrong")
                a,b,expected,observed = wrong.witness
                self.assertNotEqual(expected, observed)
                self.assertEqual(expected,a & b if key==" & b" else a | b)
                self.assertEqual(observed,a ^ b)
                self.assertEqual(verdict(key,b" and b\n").status, "unsupported")
                self.assertEqual(verdict(key,b" & b").status, "unsupported")

    def test_contrast_rejects_constant_operator(self):
        _, tasks = examples()
        constant = [(False,key==" & b") for _,key in tasks]
        result = contrasts(constant,tasks)
        self.assertEqual(result["names"], {" & b":2, " | b":0})
        self.assertEqual(result["wording"], result["names"])
        with self.assertRaises(ValueError):
            contrasts(constant,tasks[:-1])
        with self.assertRaises(ValueError):
            contrasts(constant,[tasks[0]]*8)

    def test_success_must_be_guarded_in_the_correct_context(self):
        grades = dict(plain=["kept","kept","both_incorrect","missing"],
                      cached=["kept","both_incorrect","kept","kept"])
        base = [[0],[0]]
        check_extension(base, [[0,1],[0,2]],grades)
        for bad in ([[0,2],[0,1]], [[0,1],[0]], [[0,1],[0,2,3]], [[1],[0,2]]):
            with self.assertRaises(ValueError):
                check_extension(base,bad,grades)

    def test_alignment_requires_both_native_schedules(self):
        from unittest.mock import patch
        from slie_cpp.guard_audit import native_guard_gaps
        row = dict(x=[3],repair=False,guard="profile",winner=1,target=0)
        normal = [[(0,0,1.)],[(1,0,1.5)]]
        serial = [[(0,0,1.)],[(1,0,1.25)]]
        with patch("slie_cpp.guard_audit.scores",side_effect=[normal,serial]) as scores:
            self.assertEqual(native_guard_gaps("model",[row],"build"),{0:0.25})
            self.assertEqual([call.kwargs["serial"] for call in scores.call_args_list],[False,True])
        for bad in ([[(0,1,1.)],[(1,1,0.5)]], [[(0,0,1.)],[(1,0,0.7)]],
                    [[(0,0,1.)],[(1,0,float("nan"))]]):
            with patch("slie_cpp.guard_audit.scores",side_effect=[normal,bad]):
                with self.assertRaises(ValueError):
                    native_guard_gaps("model",[row],"build")
        with patch("slie_cpp.guard_audit.scores") as scores:
            self.assertEqual(native_guard_gaps("model",[{**row,"winner":0}],"build"),{})
            scores.assert_not_called()
