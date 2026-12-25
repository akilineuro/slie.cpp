import hashlib
from pathlib import Path
import struct
import tempfile
import unittest

from experiments import operand_order as order, operand_ablation as ablation
from experiments.operand_judge import transfer, replay


class OperandOrderTests(unittest.TestCase):
    def test_new_signatures_and_swapped_inputs(self):
        fresh=order.panels()
        controls=ablation.cases()
        order.trial.pair.validate_split(order.trial.panels(),fresh)
        self.assertEqual(len({t.prompt for t in sum(controls.values(),[])}),72)
        self.assertEqual({t.left for t in fresh["operands"]},{"sun_bits"})
        self.assertEqual({t.right for t in fresh["operands"]},{"star_bits","cloud_bits"})
        self.assertFalse({t.prompt for t in sum(fresh.values(),[])} &
                         {t.prompt for t in sum(controls.values(),[])})
        for a,b in zip(controls["first_math"],controls["second_math"],strict=True):
            self.assertEqual((a.left,a.right,a.target),(b.right,b.left,b.target))

    def test_gate_at_ceiling_and_strict_gains(self):
        def arm(a,b):
            return dict(scores={k:dict(subtraction=list(range(n)),triples=n)
                                for k,n in (("operands",a),("both",b))})
        data=dict(base=arm(5,8),triple=arm(6,8),order=arm(7,8))
        self.assertTrue(all(all(g.values()) for g in transfer(data).values()))
        data["order"]["scores"]["operands"]["triples"]=6
        self.assertFalse(transfer(data)["triple"]["operands"])
        data["order"]=arm(8,7)
        self.assertFalse(transfer(data)["base"]["both"])
        data["base"]=data["order"]=arm(8,8)
        self.assertFalse(transfer(data)["base"]["strict_gain"])

    def test_replay_namespace(self):
        tasks={"operands":[],"recent_operands":[],"recent_both":[]}
        entries={"past_operands":1,"operands":2,"both":3}
        self.assertEqual(replay(tasks,entries),dict(operands=1,recent_operands=2,recent_both=3))

    def test_diagnostic_never_changes_source_or_other_projections(self):
        h,v,r=5,ablation.TOKEN+1,5
        header=b"SLIEPOS2"+struct.pack("<IIIf",h,v,r,r)+bytes(96)
        body=header+struct.pack("<25f",*range(25))+bytes(4*(v*r-1))+struct.pack("<f",1.)
        digest=hashlib.sha256(body).digest()
        with tempfile.TemporaryDirectory() as tmp:
            source=Path(tmp)/"test.slie"
            source.write_bytes(body+digest)
            blob=ablation.disable(source,digest.hex(),"00"*32)
            self.assertEqual(source.read_bytes(),body+digest)
            self.assertEqual(blob[88:200],body[88:200])
            self.assertEqual(blob[200:220],bytes(20))
            self.assertEqual(blob[220:-32],body[220:])
            self.assertEqual(hashlib.sha256(blob[:-32]).digest(),blob[-32:])
            for a,b in (("00"*32,"00"*32),(digest.hex(),"11"*32)):
                with self.assertRaises(ValueError):
                    ablation.disable(source,a,b)
