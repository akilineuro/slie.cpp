import unittest

from experiments import range_length as t,range_length_eval as ev,range_count as prompt
from experiments import range_count_fit as fit,range_count_eval as judge


def row(text):
    return dict(text=text,finish="stop",tokens=[1,2])


class RangeLengthTests(unittest.TestCase):
    def test_prompt_inputs(self):
        for c in t.CASES:
            self.assertEqual(t.question(c,"plain"),t.r.prompt(*c))
            self.assertEqual(t.question(c,"given"),t.question(c,"computed",row(str(c[1]))))
            self.assertEqual(t.question(c,"computed",row("1 <|im_end|>")),t.question(c,"plain"))
            self.assertIn(f"exactly {c[1]+1} integers",t.question(c,"offset"))
            self.assertIn(f"len(range({c[0]}, {sum(c)}))",prompt.question(c,"bare"))
            self.assertNotIn("Example:",prompt.question(c,"bare"))
            self.assertIn("respond with 7.",prompt.question(c,"seven"))
        for text in ("-1","1.0","1000","０","02","2 items","", "1\n2"):
            self.assertIsNone(t.count_value(row(text)))
        self.assertEqual(t.count_value(row(" 21\n")),21)
        self.assertIsNone(t.count_value(dict(row("21"),finish="length")))

    def test_trace_validation(self):
        table={1:(False,b"4"),2:(True,b"end")}
        original=dict(row("4"),prompt="in",cached=64)
        ev.validate(original,table,"in",3,64)
        for change in [dict(text="7"),dict(prompt="out"),dict(cached=0),dict(tokens=[2,1]),
                       dict(tokens=[True,2]),dict(tokens=[1]),dict(finish="length"),dict(tokens=[3])]:
            with self.assertRaises(ValueError):
                ev.validate(dict(original,**change),table,"in",3,64)
        ev.validate(dict(original,tokens=[1],finish="length"),table,"in",1,64)

    def test_independent_answer_verification(self):
        self.assertEqual(ev.judged(row("[1, 2]"),1,2),(True,2))
        self.assertEqual(ev.judged(row("[2, 3]"),1,2),(False,2))
        for text in ("[true, 2]","[1.0,2]","1,2","null","[1, 2] extra"):
            self.assertEqual(ev.judged(row(text),1,2),(False,None))
        self.assertEqual(ev.judged(dict(row("[1,2]"),finish="length"),1,2),(False,None))

    def test_retry_preserves_success_and_counts_failed_work(self):
        data={key:[row("1") for c in t.CASES] for key in ev.COUNTS}
        data.update({key:[row("[]") for c in t.CASES] for key in ev.LISTS})
        for k,arm in enumerate(("plain","given","using_bare")):
            i,n=t.CASES[k]
            data[arm][k]=row(str(list(range(i,i+n))))
        report=ev.summarize(data)
        self.assertEqual(report["lists"]["given"]["lost"],[t.CASES[0]])
        self.assertEqual(report["replay"]["given"],dict(retries=31,accepted=2,tokens=126))
        self.assertEqual(report["replay"]["using_bare"],dict(retries=31,accepted=2,tokens=188))

    def test_require_witnesses_and_holdouts(self):
        rows={b:[row("1") for c in t.CASES] for b in t.BACKENDS}
        train,replay=fit.split(rows)
        self.assertEqual((len(train),len(replay)),(24,8))
        self.assertTrue(set(fit.FRESH).isdisjoint(t.CASES))
        self.assertTrue({i for i,n in fit.FRESH}.isdisjoint(t.STARTS))
        rows["cpu"][0]=row("2")
        with self.assertRaises(ValueError):
            fit.split(rows)
        rows["cpu"][0]=row("not a number")
        with self.assertRaises(ValueError):
            fit.split(rows)

    def test_gate_rejects_equal_totals_with_losses(self):
        a,b=t.CASES[:2]
        gain=judge.changes([a,b],{a},{a,b})
        swapped=judge.changes([a,b],{a},{b})
        counts=dict(seen=gain,starts=gain,lengths=gain)
        self.assertTrue(judge.passed(counts,dict(all=gain),2,True))
        for key in counts:
            self.assertFalse(judge.passed({**counts,key:swapped},dict(all=gain),2,True))
        self.assertFalse(judge.passed(counts,dict(all=swapped),2,True))
        self.assertFalse(judge.passed(counts,dict(all=gain),2,False))

    def test_probe_rejects_mismatched_prefix_and_score(self):
        from io import StringIO
        from experiments.range_count_probe import inspect,WATCH
        header="row position adapter target predicted nll top_score".split()+[f"score_{w}" for w in WATCH]
        data="\t".join(header)+"\n"
        for tag in ("base","child"):
            data+=f"0\t2\t{tag}\t23\t16\t1.6\t2\t0\t2\t0\t1\t0\t0\n"
        c=(288,8)
        def probe(text,pred=16):
            return inspect(StringIO(text),"child",[b"2 58 16 23"],[c],
                           {"base":{c:[16]},"child":{c:[pred]}})
        self.assertEqual(probe(data)["failures"][0]["gap"],1.)
        self.assertEqual(probe(data)["eight_over_one"],[dict(case=c,base=-1.,correction=0.,lead=-1.)])
        for bad in (data.replace("child","base"),data.replace("1.6","nan"),
                    data.replace("1.6","0.9"),data+"0\n"):
            with self.assertRaises(ValueError):
                probe(bad)
        with self.assertRaises(ValueError):
            probe(data,23)

    def test_independent_transfer_panel(self):
        from experiments.range_metal_transfer import CASES
        self.assertEqual(len(set(CASES)),36)
        self.assertFalse({i for i,n in CASES}&{i for i,n in t.CASES+fit.FRESH})
        for i in {i for i,n in CASES}:
            self.assertEqual({n for start,n in CASES if start==i},set(t.LENGTHS)|{3,17})
