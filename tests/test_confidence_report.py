import unittest
from copy import deepcopy

from experiments.confidence_report import counts, measure, summarize


class RetentionWarnings(unittest.TestCase):
    def setUp(self):
        self.records = [dict(x=[i],y=[1,2,3],mode=mode,group=group)
                        for i,(mode,group) in enumerate((
                            ("plain","probe"),("plain","reserve"),
                            ("header","probe"),("header","reserve")))]
        self.parent = [[[j,j,0.] for j in (1,2,3)] for _ in self.records]
        self.edit = deepcopy(self.parent)

    def test_threshold_and_late_losses(self):
        self.edit[0][0][2] = .06
        self.edit[1][2][1] = 5
        self.edit[2][1][2] = .061
        self.edit[3][1][1] = 6
        result = measure(self.records,self.parent,self.edit)
        self.assertFalse(result["plain"]["confidence"])
        self.assertTrue(result["header"]["confidence"])
        self.assertEqual(result["plain"]["exact_losses"],1)
        self.assertEqual(result["plain"]["digit_losses"],0)
        self.assertEqual(result["header"]["digit_losses"],1)
        self.assertFalse(result["header"]["winner"])
        self.assertTrue(result["header"]["combined"])

    def test_reserve_never_changes_warning(self):
        before = measure(self.records,self.parent,self.edit)
        self.edit[1][0] = [1,7,45.]
        after = measure(self.records,self.parent,self.edit)
        for field in ("confidence","winner","combined","delta"):
            self.assertEqual(before["plain"][field],after["plain"][field])
        self.assertEqual(counts(list(after.values()),"exact_losses")["combined"]["missed"],1)

    def test_split_and_context_isolation(self):
        self.edit[0][0][1] = 9
        results = [dict(split=split,contexts=measure(self.records,self.parent,edit))
                   for split,edit in (("development",self.parent),("evaluation",self.edit))]
        report = summarize(results)
        self.assertEqual(report["development"]["both"]["digit_losses"]["winner"]["clear"],2)
        self.assertEqual(report["evaluation"]["plain"]["exact_losses"]["combined"]["false_alarm"],1)
        self.assertEqual(report["evaluation"]["header"]["exact_losses"]["combined"]["false_alarm"],0)

    def test_reject_missing_or_contaminated_panels(self):
        for invalid in (self.records[:3], self.records+[self.records[0]]):
            with self.assertRaises(ValueError):
                measure(invalid,self.parent,self.edit)
        self.edit[1][1][2] = float("nan")
        with self.assertRaises(ValueError):
            measure(self.records,self.parent,self.edit)
        self.parent[0][2][1] = 4
        with self.assertRaisesRegex(ValueError,"empty"):
            measure(self.records,self.parent,self.parent)

    def test_embedded_training_overlap(self):
        from experiments.confidence_report import check_training
        check_training(self.records,[dict(x=[77,78])])
        with self.assertRaisesRegex(ValueError,"audit prompt"):
            check_training(self.records,[dict(x=[77,2,78])])
