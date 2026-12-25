from unittest import TestCase
from unittest.mock import patch
from experiments import formula_holdout as h
from experiments.formula_retrieval import nearest


def answer(text):
    return {"raw":text.encode().hex()}


class Holdout(TestCase):
    def test_split_integrity(self):
        groups = h.banks()
        self.assertEqual(list(map(len,groups.values())),[16,16,12])
        self.assertEqual(len({t[0] for s in ("primary","confirmation") for t in groups[s]}),32)
        expr,coeff,_ = h.PRIMARY[0]
        with patch.object(h,"PRIMARY",h.PRIMARY+[(expr,coeff,"new_task a b Other description.")]):
            with self.assertRaises(ValueError):
                h.banks()
        with patch.object(h,"PRIMARY",[("x+y",coeff,"bad_task x y Bad reference.")]):
            with self.assertRaises(ValueError):
                h.banks()

    def test_missed_repeat(self):
        t = h.banks()["primary"][2]
        self.assertTrue(h.judge(t,answer("entry+parking+entry+parking+entry+parking\n")))
        self.assertFalse(h.judge(t,answer("entry+parking+entry+parking\n")))
        self.assertFalse(h.judge(t,answer("3*(entry+parking)")))

    def test_controls(self):
        t = h.banks()["controls"][2]
        self.assertTrue(h.judge(t,answer("observed ^ expected\n")))
        self.assertFalse(h.judge(t,answer("observed | expected\n")))
        self.assertFalse(h.judge(t,answer("sum(observed,expected)\n")))

    def test_no_label_retrieval(self):
        rows = {"b":"Area of a square", "a":"area of a circle"}
        self.assertIsNone(nearest("The areaLESS task.",rows))
        self.assertEqual(nearest("area",rows),"a")
        self.assertEqual(nearest("square area",rows),"b")

    def test_compensating_error(self):
        group = h.banks()["controls"][:2]
        p,r = map(h.q.prompt,group)
        old = {p:answer("proposed & permitted\n"),r:answer("received ^ transmitted\n")}
        new = {p:answer("proposed ^ permitted\n"),r:answer("received | transmitted\n")}
        result = h.compare(group,old,new)
        self.assertEqual(result["wins"],["mask_union"])
        self.assertEqual(result["losses"],["mask_intersection"])

    def test_swap_preserves_recipients_and_counts(self):
        from experiments.formula_swap import rotate
        original = {"p":"a","q":"a","r":"b","s":"c","t":None}
        self.assertEqual(rotate(original,2),{"p":"b","q":"c","r":"a","s":"a","t":None})
        with self.assertRaises(ValueError):
            rotate(original,1)
