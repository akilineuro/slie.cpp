from io import StringIO
import unittest

from experiments.range_continuation_eval import parse,summarize


class ContinuationTests(unittest.TestCase):
    entries = [(0,20,(1,2,True),2,11),(0,23,(1,2,True),5,60)]
    versions = ["base","p","g"]

    def setUp(self):
        self.header = "row position adapter target predicted nll top_score score_11 score_60".replace(" ","\t")+"\n"
        self.rows = []
        for _,pos,c,k,target in self.entries:
            for tag in self.versions:
                pred = target if tag=="g" else 71-target
                self.rows.append(f"0\t{pos}\t{tag}\t{target}\t{pred}\t{1.4 if pred!=target else .4}\t2\t"
                                 f"{2 if pred==11 else 1}\t{2 if pred==60 else 1}\n")

    def check(self,rows):
        return parse(StringIO(self.header+"".join(rows)),self.versions,self.entries)

    def test_identity_order_and_scores(self):
        self.assertEqual(len(self.check(self.rows)),2)
        for rows in (self.rows[:5],self.rows+self.rows[:1],self.rows[::-1]):
            with self.assertRaises(ValueError):
                self.check(rows)
        for j,value in enumerate(("1","21","p","60","11","nan","1","3","inf")):
            fields = self.rows[0].strip().split("\t")
            fields[j] = value
            with self.assertRaises(ValueError):
                self.check(["\t".join(fields)+"\n"]+self.rows[1:])

    def test_errors_beyond_a_failed_prefix(self):
        c = (1,2,True)
        def actual(text,tokens,ok):
            return {c:dict(text=text,trace=[[x] for x in tokens],ok=ok)}
        earlier = actual("[1]",[58,16,60],False)
        correct = actual("[1, 2]",[58,16,11,220,17,60],True)
        report = summarize(self.check(self.rows),(earlier,correct))
        self.assertEqual(report["changes"],dict(fixed=2))
        parent = report["metrics"]["parent"]
        self.assertEqual((parent["hidden_errors"],parent["reached"],parent["different_winners"]),(1,1,0))
        self.assertEqual((parent["premature"],parent["overshoot"]),(1,1))
        result = summarize(self.check(self.rows),(correct,earlier))["metrics"]
        self.assertEqual(result["growth"]["clean_but_wrong"],1)
        self.assertEqual(result["growth"]["different_winners"],1)

    def test_observation_precedes_transfer_label(self):
        from experiments.range_continuation_eval import partition
        c = (1,2,True)
        def classify(cpu,metal,x,y):
            data,actual = {},{}
            for backend,choice,observed in (("cpu",cpu,x),("metal",metal,y)):
                data[backend] = {(c,2):[None,None,dict(pred=choice)]}
                actual[backend] = {c:dict(text="[1" if observed else "[2",trace=[[58],[16],[observed]])}
            groups = partition(data,actual)
            return [label for label,rows in groups.items() if rows]
        self.assertEqual(classify(11,11,11,11),["preserve"])
        self.assertEqual(classify(60,60,60,60),["repair"])
        self.assertEqual(classify(60,60,60,None),["hidden"])
        self.assertEqual(classify(60,11,60,11),["disagree"])
        self.assertEqual(classify(11,11,60,11),["unstable"])

    def test_a_clean_punctuation_path_can_still_skip_the_start(self):
        from experiments.range_continuation_eval import nonpunctuation
        c,d = (79,2,True),(78,2,True)
        groups = dict(preserve=[(c,3),(c,7),(d,3)],hidden=[(d,7)],repair=[],unstable=[],disagree=[])
        actual = {b:{c:dict(ok=False,text="[80]")} for b in ("cpu","metal")}
        report = nonpunctuation(groups,actual)
        self.assertEqual(report["prompts"],1)
        self.assertEqual(report["shared_start_errors"],[(c,1)])
        actual["metal"][c]["text"] = "[70]"
        self.assertFalse(nonpunctuation(groups,actual)["shared_start_errors"])
