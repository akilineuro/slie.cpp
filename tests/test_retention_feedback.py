import unittest
from experiments import retention_feedback as trial


class RetentionTests(unittest.TestCase):
    def test_high_bits_and_unsupported(self):
        t = trial.FRESH[0]
        expr = trial.exp.answer(t)
        base = dict(ended=True,line=expr)
        for width in (8,16,32,64):
            changed = dict(ended=True,line=f"({expr}) & {2**width-1}")
            witness = trial.feedback(t,base,changed)
            self.assertEqual(witness["line"],expr)
            proof = witness["replacement"]
            self.assertEqual(proof["status"],"wrong")
            self.assertEqual((proof["expected"],proof["got"]),(2**width,0))
        unknown = dict(ended=True,line="compute()")
        self.assertEqual(trial.feedback(t,base,unknown)["replacement"]["status"],"unsupported")
        with self.assertRaises(ValueError):
            trial.feedback(t,unknown,changed)
        with self.assertRaises(ValueError):
            trial.feedback(t,base,base)

    def test_counterexamples_only(self):
        from experiments.mask_constants import probe_failure
        t = trial.FRESH[0]
        x = "("+trial.exp.answer(t)+")"
        def probe(line):
            return probe_failure(t,dict(line=line,ended=True))
        self.assertIsNone(probe(x))
        self.assertIsNone(probe("function()"))
        self.assertIsNone(probe("0 ** 20000"))
        self.assertEqual(probe(x+" & ("+x+" - 1)")["expected"],1)
        self.assertEqual(probe(x+" != 0")["expected"],2)
        self.assertEqual(probe(x+" & 0xFFFFFFFF")["expected"],2**32)

    def test_release_requirements(self):
        names = {t.name for t in trial.FRESH}
        wins = {trial.GROUPS[g][0].name for g in trial.BANKS}
        scores = {k:{n:([2,2] if k=="guarded" else [3,3]) for n in names} for k in trial.ARMS}
        good = dict(base=set(),grouped=set(),guarded=wins)
        def failures():
            return trial.compare_fresh(good,scores)[1]
        self.assertFalse(failures())
        good["guarded"].remove(trial.GROUPS["unlimited"][0].name)
        self.assertEqual(failures(),["unlimited"])
        good["base"] = names
        good["guarded"] = names
        self.assertEqual(failures(),["insufficient unsaturated groups"])
        good["guarded"] = names-{trial.GROUPS["original_controls"][0].name}
        self.assertIn("original_controls",failures())
        scores["base"].pop(next(iter(names)))
        with self.assertRaises(ValueError):
            failures()

    def test_contribution_validation(self):
        from experiments.explain_feedback import validate
        row = {}
        for key,before,after,terms in (("base_top",3,1,"-2,0"),("predicted",2,4,"0,2"),
                                       ("target",1,1,"0,0")):
            row.update({key+"_before":before,key+"_after":after,key+"_terms":terms})
        validate(row,2)
        for key,value in (("predicted_terms","0,3"),("base_top_terms","nan,0"),("target_terms","0")):
            with self.assertRaises(ValueError):
                validate({**row,key:value},2)

    def test_ablation_only_changes_one_projection(self):
        from experiments.ablate_feedback import disable
        from pathlib import Path
        import hashlib
        import struct
        import tempfile
        blob = b"SLIESGN1"+struct.pack("<IIIf",2,3,2,2.)+bytes(96)
        blob += struct.pack("<10f",1,-1,-1,1,0,-1,0,0,1,0)
        digest = hashlib.sha256(blob).digest()
        with tempfile.TemporaryDirectory() as root:
            file = Path(root)/"fixture"
            file.write_bytes(blob+digest)
            changed = disable(file,digest.hex(),2)
            self.assertEqual(changed[120:128],bytes(8))
            self.assertEqual(changed[128:-32],blob[128:])
            self.assertEqual(changed[-32:],hashlib.sha256(changed[:-32]).digest())
            self.assertEqual(file.read_bytes(),blob+digest)
            for token in (-1,0,1,3):
                with self.assertRaises(ValueError):
                    disable(file,digest.hex(),token)
            with self.assertRaises(ValueError):
                disable(file,"0"*64,2)
