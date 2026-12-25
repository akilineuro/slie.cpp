from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from experiments import range_joint as protocol
from experiments.range_joint_eval import judge


class JointTrial(unittest.TestCase):
    def test_disjoint_prompts_and_budget(self):
        groups = protocol.panels()
        cases = sum(protocol.HISTORY,[])+sum(groups.values(),[])
        self.assertEqual(len({protocol.r.prompt(*case) for case in cases}),272)
        self.assertEqual({k:len(cases) for k,cases in groups.items()},
                         dict(starts=16,lengths=16,both=16))
        for start,length,hit in sum(groups.values(),[]):
            self.assertLess(len(str(list(range(start,start+length)))),80)
            self.assertTrue(hit)

    def test_exact_failures_and_carries(self):
        def witness(start,seq,finish="stop",hit=True):
            return protocol.witness((start,4,hit),dict(text=str(list(seq)),finish=finish))
        self.assertEqual(witness(59,range(60,63)),0)
        self.assertEqual(witness(58,range(59,62)),1)
        self.assertEqual(witness(9,range(9,14)),"end")
        self.assertIsNone(witness(9,range(10,13)))
        self.assertIsNone(witness(58,range(59,63)))
        self.assertIsNone(witness(58,range(59,62),"length"))
        self.assertIsNone(witness(58,range(59,62),hit=False))

    def test_target_boundary(self):
        spec = dict(train=[((58,8,True),1),((7,4,True),"end")],protect=[(17,6,True)])
        a = SimpleNamespace(build=Path("build"),model="test")
        raw = b"1 2\n58 20 23 11 220 20 24 60\n3\n58 22 11 220 23 60\n4 5\n58 16 22 11 220 16 23 60\n"
        with patch.object(protocol.subprocess,"check_output",return_value=raw):
            data,count = protocol.encode(a,spec)
        self.assertEqual(count,2)
        self.assertEqual(data,b"4 1 2 58 20 23\n6 3 58 22 11 220 23 60\n"
                              b"4 4 5 58 16 22\n9 4 5 58 16 22 11 220 16 23 60\n")
        with patch.object(protocol.subprocess,"check_output",return_value=raw.replace(b"20 23",b"20 22")):
            with self.assertRaises(ValueError):
                protocol.encode(a,spec)

    def test_full_gate(self):
        arms = {k:({1},{2},{1,2,3}) for k in protocol.panels()}
        def ok(data=arms,old={4,5}):
            return judge({4},old,{5},data)["passed"]
        self.assertTrue(ok())
        self.assertFalse(ok(old={4}))
        self.assertFalse(ok(old={5}))
        for key in arms:
            self.assertFalse(ok({k:v for k,v in arms.items() if k!=key}))
            for loss in (1,2,3):
                self.assertFalse(ok({**arms,key:({1},{2},{1,2,3}-{loss})}))


class RangeTrace(unittest.TestCase):
    @staticmethod
    def decision(token):
        from experiments.range_decisions import WATCH
        return token,[1. if k==token else 0. for k in WATCH]

    def test_first_different_digit_and_stop_choice(self):
        from experiments.range_decisions import fork
        f = self.decision
        for a,b,label in (([58,18],[58,19],"opening"),([58,18,11,15],[58,18,11,19],"later_digit"),
                          ([58,18,11],[58,18,60],"earlier_close"),([58,18,60],[58,18,11],"later_close")):
            row = fork(list(map(f,a)),list(map(f,b)))
            self.assertEqual(row["position"],len(a)-1)
            self.assertEqual(row["decision"],label)
            self.assertEqual((row["old_lead"],row["new_lead"]),(1.,1.))
        self.assertIsNone(fork([f(18)],[f(18)]))
        with self.assertRaises(ValueError):
            fork([f(18)],[f(18),f(19)])

    def test_reconstruct(self):
        from experiments.range_decisions import validate
        trace = [self.decision(t) for t in (58,18,60,151645)]
        row = dict(text="[3]",trace=trace,finish="stop")
        validate(row,48)
        for bad in (dict(row,text="[4]"),dict(row,finish="length"),
                    dict(row,trace=trace[:-1]),dict(row,trace=trace[::-1])):
            with self.assertRaises(ValueError):
                validate(bad,48)
        trace[0][1][0]=-1.
        with self.assertRaises(ValueError):
            validate(row,48)


class Interventions(unittest.TestCase):
    def test_only_selected_projection_is_replaced(self):
        import hashlib
        import struct
        from experiments.range_ablation import restore
        from experiments.range_boundary import pair

        def fixture(values,parent=bytes(32)):
            raw = bytearray(b"SLIEPOS2"+struct.pack("<IIIf",2,61,2,2.)+bytes(64)+parent)
            raw.extend(struct.pack("<4f",*values))
            raw.extend(bytes(61*8))
            struct.pack_into("<f",raw,136+60*8,1.)
            struct.pack_into("<f",raw,136+22*8+4,1.)
            return bytes(raw)+hashlib.sha256(raw).digest()

        old = fixture([1.,2.,3.,4.])
        new = fixture([5.,6.,7.,8.],old[-32:])
        bracket = restore(old,new)
        both = pair(old,new)
        self.assertEqual(struct.unpack_from("<4f",bracket,120),(1.,2.,7.,8.))
        self.assertEqual(both[120:-32],old[120:-32])
        for raw in (bracket,both):
            self.assertEqual(raw[88:120],new[-32:])
            self.assertEqual(raw[-32:],hashlib.sha256(raw[:-32]).digest())
        with self.assertRaises(ValueError):
            restore(old,new,23)
        with self.assertRaises(ValueError):
            restore(old,new[:-1]+bytes([new[-1]^1]))
        with self.assertRaises(ValueError):
            restore(old,fixture([1.,2.,7.,8.],old[-32:]))
