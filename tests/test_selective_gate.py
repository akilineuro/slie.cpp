import math
import unittest

from experiments import selective_gate as gate
from experiments.gate_divergence import divergent_position


class SelectiveTests(unittest.TestCase):
    def test_hard_separation(self):
        self.assertEqual(gate.midpoint([.125,.25],[.75,1]),.5)
        for a,b in (([],[1]),([1],[]),([.4],[.4]),([.6],[.5]),([1],[1+1e-10]),
                    ([1],[math.inf]),([math.nan],[1]),([-1],[2])):
            with self.assertRaises(ValueError):
                gate.midpoint(a,b)

    def test_shared_prefix(self):
        first = [[42,"",None],[23,"",None],[15,"",None]]
        second = first[:2]+[[11,"",None]]
        self.assertEqual(divergent_position(first,second),2)
        with self.assertRaises(ValueError):
            divergent_position(first,first[:1])

    def test_candidate_must_pass_each_group(self):
        names = {t.name for t in gate.FRESH}
        good = dict(base=set(),guarded=names,gated={gate.GROUPS[k][0].name for k in gate.BANKS})
        scores = {k:{n:([3,3] if k=="base" else [2,2]) for n in names} for k in gate.ARMS}
        def failures():
            return gate.prior.compare_fresh(good,scores,gate.GROUPS,arms=gate.ARMS)[1]
        self.assertFalse(failures())
        good["gated"].remove(gate.GROUPS["unlimited"][0].name)
        self.assertEqual(failures(),["unlimited"])
        good["base"].add(gate.GROUPS["original_controls"][0].name)
        self.assertIn("original_controls",failures())

    def test_forced_branches_preserve_the_shared_prefix(self):
        from experiments.operator_branches import forks
        common = [[320,"2028",None]]
        a,b = common+[[760,"207c",None]],common+[[6306,"205e",None]]
        self.assertEqual(forks(a,b), {"|":a,"^":b})
        for bad in (a,[[320,"28",None],b[1]],common+[[6306,"205e","stop"]],
                    common+[[6306,"2026",None]]):
            with self.assertRaises(ValueError):
                forks(a,bad)

    def test_ending_margin(self):
        from experiments.ending_intervention import multiplier
        self.assertEqual(multiplier([(1.,1.),(2.75,2.)]),1.5)
        for pairs in ([],[(1.,0.)],[(2.,1.)],[(0.,2.)],[(math.inf,1.)],[(1.,math.nan)]):
            with self.assertRaises(ValueError):
                multiplier(pairs)

    def test_gated_projection_isolation(self):
        import hashlib
        import struct
        import tempfile
        from pathlib import Path
        from experiments.ablate_feedback import disable, rescale
        blob = b"SLIEGAT1"+struct.pack("<IIIf",3,4,3,3.)+bytes(96)
        blob += struct.pack("<21f",1,-1,0,-1,1,0,2,3,4,0,-1,0,0,0,1,1,0,0,0,0,0)
        blob += struct.pack("<If",2,.1)
        digest = hashlib.sha256(blob).digest()
        with tempfile.TemporaryDirectory() as root:
            path = Path(root)/"fixture"
            path.write_bytes(blob+digest)
            for factor in (0.,1.5):
                changed = rescale(path,digest.hex(),1,factor)
                self.assertEqual(changed[:56],blob[:56])
                self.assertEqual(changed[88:144],blob[88:144])
                self.assertEqual(struct.unpack_from("<fff",changed,144),(2*factor,3*factor,4*factor))
                self.assertEqual(changed[156:-32],blob[156:])
                self.assertEqual(changed[-32:],hashlib.sha256(changed[:-32]).digest())
            self.assertEqual(path.read_bytes(),blob+digest)
            for factor in (-1.,math.inf,math.nan):
                with self.assertRaises(ValueError):
                    rescale(path,digest.hex(),1,factor)
            with self.assertRaises(ValueError):
                disable(path,digest.hex(),0)
            path.write_bytes(blob[:-8]+digest)
            with self.assertRaises(ValueError):
                disable(path,digest.hex(),1)

    def test_ending_fixtures_and_scale_bounds(self):
        from experiments import ending_validation as trial
        from experiments.plain_operator import bound
        self.assertEqual(set(trial.GROUPS),set(gate.GROUPS))
        known = {t.prompt for t in gate.HISTORY+gate.FRESH}
        prompts = {t.prompt for t in trial.FRESH}
        self.assertEqual(len(prompts),48)
        self.assertFalse(prompts & known)
        for label,tasks in trial.GROUPS.items():
            self.assertEqual([t.target for t in tasks],list("&&&&||||" if label.endswith("_controls") else "^"*8))
        self.assertIsNone(bound(1,2,0))
        self.assertEqual(bound(1,4,2),1.5)
        for invalid in (-1.,math.nan,math.inf):
            with self.assertRaises(ValueError):
                bound(1,2,invalid)
