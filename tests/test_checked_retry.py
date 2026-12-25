from copy import deepcopy
import unittest
from experiments.audit_checked_retry import verify_sweep
from experiments.checked_retry import verdict


class CheckedRetry(unittest.TestCase):
    def setUp(self):
        keys = list("abcd")
        cases = [(x,y,x+y) for x in range(5) for y in range(5)]
        self.spec = dict(contracts={k:("grid","x","y",cases) for k in keys},
                         rendered={k:k.upper() if k!="c" else k for k in keys},
                         lengths={k:1 if k.islower() else 2 for k in "abcdABD"},
                         hits={k:int(k.isupper()) for k in "abcdABD"},examples=["e"])
        def row(raw,hit=0):
            return dict(prompt=1+hit,hit=hit,first=1,end=2,raw=raw.hex(),generated=[1])
        initial = dict(a=row(b"x+y\n"),b=row(b"x-y\n"),c=row(b"x*y\n"),d=row(b"call()\n"))
        stats = dict(resident=64,reserved=64,capacity=1536,active=0,queued=0,
                     pending_prefill=0,processed=0,hits=0)
        self.batch = dict(initial=initial,retry={"b":row(b"y+x\n",1)},selected=["b"],ms=7)
        self.event = dict(i=0,mode="checked",ms=8,batches=[self.batch],before=stats,
                          after=dict(stats,processed=5,hits=1))

    def audit(self):
        return verify_sweep(self.event,self.spec,list("abcd"),"checked",0)

    def test_gate(self):
        chosen,counts,_ = self.audit()
        self.assertEqual(chosen["b"],self.batch["retry"]["b"])
        self.assertEqual(counts["fail"],2)
        self.assertEqual(counts["unknown"],1)
        self.assertEqual(counts["switches"],1)

    def test_tamper(self):
        for name,value in (("retry",{}),("selected",["c"]),("selected",[]),("ms",50)):
            original = deepcopy(self.batch)
            self.batch[name] = value
            with self.assertRaises(ValueError):
                self.audit()
            self.batch.update(original)
        self.batch["retry"]["b"]["raw"] = b"x-y\n".hex()
        with self.assertRaises(ValueError):
            self.audit()

    def test_unknown_contract(self):
        with self.assertRaises(ValueError):
            verdict(("untrusted","x","y",[]),self.batch["initial"]["a"])
