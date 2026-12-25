from pathlib import Path
from types import SimpleNamespace
import unittest

from experiments import range_digits as trial,range_digits_eval as evaluation
from experiments.range_decisions import WATCH,TEXT


def output(text,ok=False):
    trace=[]
    for char in text:
        token=next(t for t,x in TEXT.items() if x==char)
        trace.append((token,[float(w==token) for w in WATCH]))
    return dict(text=text,trace=trace,ok=ok)


class DigitGuardTests(unittest.TestCase):
    def test_unseen_groups(self):
        g=trial.trial.growth
        old=sum(g.joint.HISTORY,[])
        for stage in (g.joint,g.previous,g,trial.trial,trial.early):
            old+=sum(stage.panels().values(),[])
        held=sum(trial.panels().values(),[])
        self.assertEqual(len(held),48)
        self.assertEqual(len({trial.r.prompt(*c) for c in old+held}),512)
        self.assertLess(max(len(trial.answer(c)) for c in held),128)
        self.assertEqual({n for i,n,h in held}-{n for i,n,h in old},{20,21})
        self.assertFalse({i for i,n,h in old}&{i for i,n,h in trial.panels()["starts"]})

    def test_digits_before_endpoint_and_comma(self):
        a,b,c=(182,1,True),(98,3,True),(1,1,True)
        rows={a:output("[182, 183]"),b:output("[98, 99]"),c:output("[1, 2]")}
        train=[(a,4),(b,7),(c,2)]
        parents=dict(cpu=rows,metal=rows)
        self.assertEqual(trial.digit_guards(train,parents),[(b,6),(a,2),(a,3)])
        for bad in ("[1]","[112]","[18]"):
            with self.assertRaises(ValueError):
                trial.digit_guards(train,dict(cpu=rows,metal={**rows,a:output(bad)}))
        for invalid in ([(c,2)],[(a,2)],[(a,10)]):
            with self.assertRaises(ValueError):
                trial.digit_guards(invalid,parents)

    def test_recovered_digit_is_not_a_recovered_answer(self):
        c=(182,1,True)
        before={c:output("[1]")}
        parent={c:output("[182, 183]")}
        points=[(c,2),(c,3)]
        report=evaluation.outcomes(parent,before,parent,points)
        self.assertEqual(report["transitions"],{"closed/kept":1,"unreached/kept":1})
        self.assertEqual(report["rescued"],[c])
        self.assertFalse(report["completed"])
        self.assertEqual(evaluation.outcomes(parent,before,{c:output("[182]",True)},points)["completed"],[c])
        with self.assertRaises(ValueError):
            evaluation.outcomes(parent,before,parent,[(c,1)])
        with self.assertRaises(ValueError):
            evaluation.outcomes(before,parent,parent,points)

    def test_history_paths(self):
        args=SimpleNamespace(growth=Path("seven"),eighth=Path("eight"),ninth=Path("nine"))
        spec=dict(history=list(range(4)),sibling="eight",ninth="nine")
        paths=[str(trial.ev.parent_record(args,spec,"cpu",i)) for i in range(4)]
        self.assertEqual(paths,["seven/cpu-history0.json","seven/cpu-child.json",
                                "eight/cpu-parent.json","nine/cpu-parent.json"])

    def test_ordered_pack_and_recipe(self):
        data=b"4 1 2 3 4 5\n1 1 2\n2 1 2 3\n3 1 2 3 4\n"
        self.assertEqual(trial.ev.capture_counts(data,1), (4,14))
        self.assertEqual(trial.ev.capture_counts(data,1,True), (6,8))
        stats=dict(parent_id="a"*64)
        self.assertNotEqual(trial.ev.recipe(data,3,stats),trial.ev.recipe(data,3,stats,True))

    def test_matched_probe_checks_digit_scores_and_order(self):
        from io import StringIO
        from experiments import range_digits_probe as probe
        header="row position adapter target predicted nll top_score score_11 score_60 score_23".replace(" ","\t")+"\n"
        entries=[(0,10,(180,1,True),2,23),(1,12,(180,1,True),4,60)]
        rows=[]
        for i,pos,c,k,target in entries:
            for tag in probe.NAMES:
                pred=60 if tag=="ninth" else target
                rows.append(f"{i}\t{pos}\t{tag}\t{target}\t{pred}\t1.1\t2\t0\t{2 if pred==60 else 1}\t{2 if pred==23 else 1}\n")
        def parse(body,watch=(11,60,23)):
            return probe.parse(StringIO(header+body),probe.NAMES,entries,watch)
        body="".join(rows)
        report=probe.summarize(parse(body),entries)
        self.assertEqual(report["digits"]["by_arm"]["ninth"]["correct"],0)
        self.assertEqual(report["repairs"]["by_arm"]["ordered"]["correct"],1)
        self.assertEqual(report["digits"]["differing_winners"],0)
        for bad in (body.replace("base","ninth",1),body.replace("0\t1\t2\n","0\t1\t3\n",1)):
            with self.assertRaises(ValueError):
                parse(bad)
        with self.assertRaises(ValueError):
            parse(body,(11,60,23,23))

    def test_first_error_classes(self):
        case=(180,2,True)
        samples={"correct":"[180, 181]","early_close":"[180]","continued":"[180, 181, 182]",
                 "first_value":"[181, 182]","later_value":"[180, 180]","cut_number":"[1]",
                 "truncated":"[180,","missing_value":"[]","other":"{}"}
        for label,text in samples.items():
            row=dict(start=180,length=2,hit=True,text=text,ok=label=="correct",
                     finish="length" if label=="truncated" else "stop")
            self.assertEqual(evaluation.fresh_failures([case],[row]),{label:1})
        with self.assertRaises(ValueError):
            evaluation.fresh_failures([case],[dict(row,ok=True)])
