from importlib.util import find_spec
import unittest

from experiments.lexicon_panel import design


class FrozenBank(unittest.TestCase):
    def test_disjoint_prompts_and_contrasts(self):
        panels = design()
        prompts = [p for rows in panels.values() for p,a in rows]
        self.assertEqual(len(prompts),len(set(prompts)))
        for family in ("A","B"):
            learned = {a for _,a in panels[family+"_teach"]}
            for label in ("novel","wording"):
                rows = panels[family+"_"+label]
                self.assertTrue(learned.isdisjoint(a for _,a in rows))
                for left,right in zip(rows[:2],rows[2:],strict=True):
                    self.assertNotEqual(left[1],right[1])
                    self.assertEqual(left[1].split("(")[1],right[1].split("(")[1])
        self.assertEqual(len(set(a for p,a in panels["combine"])),4)

    def test_operation_labels(self):
        ops = {"zirva":"min","brelto":"max","nuvik":"sum","pelda":"len"}
        for key,rows in design().items():
            for prompt,answer in rows:
                names = sorted((n for n in ops if n in prompt),key=prompt.index)
                if key == "combine":
                    outer,inner = (ops[n] for n in names)
                    self.assertEqual(answer,f" {outer}(map({inner}, rows))")
                elif key.endswith(("teach","novel","wording")):
                    self.assertTrue(answer.startswith(" "+ops[names[0]]+"("))


@unittest.skipUnless(find_spec("numpy"),"requires numerical extras")
class FirstErrors(unittest.TestCase):
    def test_predecessor_and_conditional_targets_excluded_from_repairs(self):
        from slie_cpp.sequence_proposal import decisions
        seq = [([1],[2,3]),([4],[5,6,7])]
        repairs,guards = decisions(seq,[("earned","repair"),("earned","repair","conditional")],1)
        self.assertEqual([r["target"] for r in repairs],[6])
        self.assertEqual([r["target"] for r in guards],[2,5])
        self.assertEqual(repairs[0]["x"],[4,5])

    def test_invalid_evidence(self):
        from slie_cpp.sequence_proposal import decisions
        for roles in ([],[("repair","earned")],[("earned",)]):
            with self.assertRaises(ValueError):
                decisions([([1],[2,3])],roles,0)

    def test_protected_direction_can_keep_prior_lead(self):
        import numpy as np
        from slie_cpp.sequence_proposal import propose
        a = np.array([[1.,1.],[-1.,0.]])
        b = np.array([2.,.35])
        ordinary,_ = propose(a[:1],b[:1])
        protected,_ = propose(a,b)
        self.assertLess(a[1] @ ordinary,0.)
        np.testing.assert_allclose(a @ protected,b,atol=1e-6)


class Review(unittest.TestCase):
    def test_equal_totals_can_hide_losses(self):
        from experiments.lexicon_review import changes
        left = [[True,True],[False,False]]
        item = changes(left,left[::-1],1)
        self.assertEqual(item["lost"],[0])
        self.assertEqual(item["gained"],[1])
        with self.assertRaises(ValueError):
            changes(left,left[:1],1)

    def test_constant_response_is_not_paired_success(self):
        from experiments.lexicon_review import contrast
        cases = [[True,True,"a"],[True,True,"b"],[False,False,"a"],[False,False,"b"]]
        self.assertEqual(contrast(cases),dict(both=[],identical=[0,1]))


class Contrast(unittest.TestCase):
    def test_direction_and_shared_preference(self):
        from experiments.lexicon_contrast import decompose, contrasts
        self.assertEqual(len(list(contrasts(design()))),8)
        same = decompose([-1,-4],[-2,-5])
        self.assertFalse(same["both"])
        self.assertEqual(same["preference"],3)
        self.assertEqual(same["sensitivity"],0)
        switched = decompose([-1,-4],[-5,-2])
        self.assertTrue(switched["both"])
        self.assertEqual(switched["preference"],0)
        self.assertEqual(switched["sensitivity"],3)
        self.assertFalse(decompose([-4,-1],[-2,-5])["both"])
