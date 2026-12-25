import math
import unittest
from experiments.analyze_operator_choices import ablate,margin_transitions,HEADER,OPS,contrast,parse,summarize,decompose,verify_trial,q,PACKET


class OperatorChoices(unittest.TestCase):
    def test_shared_and_independent(self):
        ids = dict(zip(OPS,[3,4,5],strict=True))
        names = ["base","other"]
        def line(i,name,op):
            return f"{i}\t{name}\t2\t{ids[op]}\t7\t{2+OPS.index(op)}"
        rows = [HEADER]+[line(0,n,k) for n in names for k in OPS]
        reference = [HEADER]+[line(i,n,k) for i,k in enumerate(OPS) for n in names]
        def read(data,separate=False):
            return parse(data,names,[(9,10)],ids,separate)
        self.assertEqual(read(rows),read(reference,True))
        for bad in (rows[:-1],rows+[""],reference,list(reversed(rows)),
                    [HEADER,rows[1].replace("base","other"),*rows[2:]],
                    [HEADER,rows[1][:-1]+"nan",*rows[2:]],
                    [HEADER,rows[1][:-1]+"0",*rows[2:]],
                    [row.replace("\t7\t","\t5\t") for row in rows],
                    [HEADER,rows[1].replace("\t7\t","\t3\t"),*rows[2:]]):
            with self.assertRaises(ValueError):
                read(bad)

    def test_instruction_effect_ignores_constant_bias(self):
        ids = dict(zip(OPS,[3,4,5],strict=True))
        def experiment(bias):
            rows = []
            for op in OPS:
                row = {k:10.-(k==op)-bias*(k=="^") for k in OPS}
                row["prediction"] = ids[min(OPS,key=row.get)]
                rows.append(row)
            return summarize(rows*8+[rows[0]],ids)
        plain,biased = experiment(0),experiment(3)
        self.assertEqual(plain["correct"],24)
        self.assertAlmostEqual(plain["margin_loss"],math.log(2))
        self.assertEqual(plain["unit_margin_count"],24)
        self.assertGreater(biased["margin_loss"],plain["margin_loss"])
        self.assertEqual(biased["correct"],8)
        self.assertEqual(biased["strict_assignments"],8)
        self.assertAlmostEqual(plain["assignment_nll"],biased["assignment_nll"])
        self.assertAlmostEqual(plain["assignment_nll"],math.log(1+3*math.exp(-2)+2*math.exp(-3)))
        for k in OPS:
            self.assertEqual(plain["operations"][k]["instruction_effect"],
                             biased["operations"][k]["instruction_effect"])
        self.assertGreater(biased["operations"]["^"]["mean_preference"],0)

    def test_ties_and_wrong_assignment(self):
        tie = dict.fromkeys(OPS,math.log(4))
        self.assertEqual(contrast([tie]*3)["assignment_gap"],0)
        wrong = [{k:2.+(k==op) for k in OPS} for op in OPS]
        self.assertLess(contrast(wrong)["assignment_gap"],0)
        with self.assertRaises(ValueError):
            contrast(wrong[:2])

    def test_centered_changes(self):
        base = [dict.fromkeys(OPS,2.)]*25
        # A shared shift in odds accounts for the entire change.
        biased = [dict(zip(OPS,[1.,2.,3.],strict=True))]*25
        self.assertEqual(decompose(base,biased)["shared_fraction"],1.)
        self.assertIsNone(decompose(base,base)["shared_fraction"])
        # Each instruction promotes only its own operator, canceling in the mean.
        varying = [{k:(1. if k==op else 2.) for k in OPS} for op in OPS]*8+[biased[-1]]
        self.assertAlmostEqual(decompose(base,varying)["shared_fraction"],0.,places=12)
        self.assertEqual(decompose(base,biased)["groups"]["tag_mask"]["common"]["^"],1.)
        with self.assertRaises(ValueError):
            decompose(base[:-1],biased)

    def test_full_sequence_reproduction(self):
        p = q.prompt(PACKET)
        ids = {p:(10,),p+" "+PACKET[2]:(10,11)}
        source = {p:dict(predictions=[11,12],losses=[1.,2.])}
        detail = [[(11,1.),(12,2.)]]
        rows = [{"prediction":12,"&":2.00002}]
        def verify():
            return verify_trial(source,[PACKET],ids,rows,detail)
        self.assertEqual(verify()["above_1e_5"],1)
        rows[0]["prediction"] = 13
        with self.assertRaisesRegex(ValueError,"winner"):
            verify()
        detail[0][0] = (11,1.00000001)
        with self.assertRaisesRegex(ValueError,"score mismatch"):
            verify()

    def test_three_way_ablation(self):
        base = [dict.fromkeys(OPS,3.)]*25
        rows = [{k:3.-(k==op)-2*(k=="^") for k in OPS} for op in OPS]*8+[base[-1]]
        report = ablate(base,rows,decompose(base,rows)["groups"])
        self.assertEqual(report["base"]["correct"],0)
        self.assertEqual(report["interaction_only"]["correct"],24)
        self.assertEqual(report["shared_only"],report["both"])
        self.assertEqual(report["both"]["correct"],8)
        self.assertIn("tag_mask/^",report["both"]["wins"])
        reverse = ablate(rows,base,decompose(rows,base)["groups"])
        self.assertEqual(reverse["both"]["losses"],report["both"]["wins"])
        with self.assertRaises(ValueError):
            ablate(rows,base[:-1],{})

    def test_margin_transitions(self):
        def trial(values):
            return {"groups":{i:{"margins":dict.fromkeys(OPS,v)} for i,v in enumerate(values)}}
        a = trial([0,1,-2,-1,-1])
        b = trial([1,0,-1,-2,-1])
        changes = margin_transitions(a,b)["^"]
        self.assertEqual(changes["mean_gain"],0)
        self.assertEqual(changes["crossed_up"],[0])
        self.assertEqual(changes["crossed_down"],[1])
        self.assertEqual(changes["improved_but_behind"],[2])
        self.assertEqual(changes["widened_deficit"],[3])
        with self.assertRaises(ValueError):
            margin_transitions(a,trial([0]))
