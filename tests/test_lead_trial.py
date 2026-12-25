import unittest

from experiments.lead_trial import queue_audit
from experiments.pressure_shapes import pending_counts
from experiments.triple_replay import combine, panels, pair
from experiments.triple_decision import transfer_gate, prior_losses


class Admission(unittest.TestCase):
    def test_pending(self):
        rows={i:dict(count=1) for i in (1,2)}
        ticks=[dict(begin=3,first=[(i,i,0,1)],chunks=[(i,1)],events=[(i,1,0)]) for i in rows]
        self.assertEqual(pending_counts(ticks,rows,1),[1,0])
        ticks[0]["begin"]=0
        with self.assertRaises(ValueError):
            pending_counts(ticks,rows,1)

    def test_cohorts(self):
        ticks=[dict(begin=4,first=[(i,i,0,1) for i in (1,2,3)],chunks=[(3,1),(2,1)]),
               dict(begin=5,first=[],chunks=[(2,1),(1,1)])]
        result=queue_audit(ticks,2)
        self.assertEqual(result["max_bypasses"],2)
        self.assertEqual(result["passed_over"],1)
        with self.assertRaises(ValueError):
            queue_audit(ticks,1)
        ticks[0]["chunks"].append((1,1))
        self.assertEqual(queue_audit(ticks,0)["moves"],[])
        ticks[0]["begin"]=2
        with self.assertRaises(ValueError):
            queue_audit(ticks,2)


class Replay(unittest.TestCase):
    def test_protocol(self):
        a=[[1,i,271] for i in range(31)]
        b=a.copy()
        b[1]=[1,45,271]
        self.assertEqual(combine(a,b),a[:2]+[b[1]]+a[2:])
        for index in (0,1,30):
            mutated=b.copy()
            mutated[index]=[1,45,200]
            with self.assertRaises(ValueError):
                combine(a,mutated)
        fresh=panels()
        pair.validate_split({},fresh)
        with self.assertRaises(ValueError):
            pair.validate_split({"old":fresh["same"]},fresh)

    def test_transfer(self):
        def arm(n):
            return dict(scores={k:dict(triples=n,subtraction=list(range(n)))
                                for k in ("same","operands","wording","both")})
        gates=transfer_gate(dict(control=arm(1),diverse=arm(2),triple=arm(2)))
        self.assertTrue(all(gates["control"].values()))
        self.assertFalse(any(gates["diverse"].values()))
        self.assertEqual(prior_losses(dict(historical={"a":[1]},fresh={"b":[2]},discovery={"variants":[3]})),
                         dict(history_a=[1],b=[2],variants=[3]))
