import unittest
from experiments import sequence_margin as trial
from experiments.audit_sequence import check,compile_ops
from experiments.mask_semantics import classify


class SequenceTrialTests(unittest.TestCase):
    def test_independent_parser(self):
        t=trial.FRESH[0]
        for line,status in [
                ("(before_bits | after_bits) & ~(before_bits & after_bits)","correct"),
                ("before_bits ^ after_bits & before_bits","wrong"),
                ("~(~before_bits ^ after_bits)","correct"),
                ("(before_bits & after_bits) ^ before_bits","wrong"),
                ("before_bits + after_bits","unsupported"),
                ("before_bits.__class__","unsupported"),
                ("f(before_bits)","unsupported"),("before_bits ^","unsupported"),
                ("~"*300+"before_bits","unsupported")]:
            row=dict(line=line,ended=True)
            self.assertEqual(check(t,row),status)
            self.assertEqual(classify(t,row)["status"],status)
        self.assertIsNone(compile_ops(t,"before_bits after_bits"))

    def test_gate_blocks_single_lost_equivalent_answer(self):
        def wrong():
            return dict(line=" 0",ended=True,tokens=1,ok=False)
        base={n:wrong() for n in trial.BY_NAME}
        candidate={n:wrong() for n in trial.BY_NAME}
        chosen={}
        for label in ("primary","transfer"):
            chosen[label]={t.name:{} for t in trial.prev.GROUPS[label][:4]}
            for n in chosen[label]:
                t=trial.BY_NAME[n]
                base[n]=dict(line=f" {t.left} & {t.right}",ended=True,tokens=6,ok=False)
                chosen[label][n]={k:classify(t,base[n]) for k in ("q8","float")}
            for n in [trial.GROUPS[label][0].name,*chosen[label]]:
                t=trial.BY_NAME[n]
                candidate[n]=dict(line=trial.exp.answer(t),ended=True,tokens=6,ok=True)
        rows={k:dict(base=base,sequence=candidate) for k in ("cpu","metal")}
        scores={k:{t.name:v for t in trial.SCORED} for k,v in (("base",1.),("sequence",.95))}
        self.assertTrue(trial.judge(rows,scores,chosen)["passed"])
        n="spec_relay_bits_in_both"
        base[n]=dict(line="(before_bits & after_bits) | (after_bits & before_bits)",ended=True,tokens=14,ok=False)
        result=trial.judge(rows,scores,chosen)
        self.assertFalse(result["passed"])
        self.assertEqual(result,trial.judge(dict(reversed(rows.items())),scores,chosen))
        self.assertEqual(result["summary"]["cpu"]["change"]["losses"],[n])
        with self.assertRaises(ValueError):
            trial.judge({"cpu":rows["cpu"]},scores,chosen)
        with self.assertRaises(ValueError):
            trial.judge(rows,scores,dict(chosen,primary=chosen["transfer"]))
        with self.assertRaises(ValueError):
            trial.judge(rows,scores,dict(chosen,primary={}))
        scores["base"][trial.SCORED[0].name]=float("nan")
        with self.assertRaises(ValueError):
            trial.judge(rows,scores,chosen)

    def test_selection_requires_both_modes(self):
        rows={k:{t.name:dict(ended=True,line=f" {t.left} & {t.right}") for t in trial.TRAIN}
              for k in ("q8","float")}
        for t in trial.TRAIN[:9]:
            rows["float"][t.name]["ended"]=False
        with self.assertRaises(ValueError):
            trial.select(rows)
