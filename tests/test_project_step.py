"""Independent audit must reject altered parentage, payloads, scores and factors."""
from hashlib import sha256
from pathlib import Path
import struct
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"experiments"))
from audit_project_step import factors, rescore


def seal(raw):
    return raw+sha256(raw).digest()


class ProjectStepAudit(unittest.TestCase):
    def setUp(self):
        self.data = "1 2 3\n1 3 2\n"
        header = b"SLIEOUT1"+struct.pack("<IIIf", 4, 4, 4, 4.0)+bytes(32)
        self.parent = seal(header + bytes(64+128))
        pid = self.parent[-32:].hex()
        original = sha256(("project-v1/1/slie-fit-v1/q8/fp32/r4/a4/seed42/lr0.05/clip1/epochs3\n"+self.data).encode())
        recipe = sha256(f"project-step-v1/freeze-b/1e-5/top1/{pid}/{original.hexdigest()}".encode()).digest()
        self.child = seal(header+recipe+self.parent[-32:]+struct.pack("<f", 1.)+bytes(124))
        self.fit = dict(parent_id=pid, adapter_id=self.child[-32:].hex(), recipe_id=recipe.hex(),
                        max_protected_logit_drift="0", peak_step_drift="1e-6", protected_top1_changes="0",
                        protected_targets="1", protected_rank="1", targets="1", examples="2", steps="2",
                        initial_nll="2", training_nll="1")

    def test_factor_guards(self):
        self.assertEqual(factors(self.parent, self.child, self.fit, self.data, 3, 1), 4)
        for patch in [dict(parent_id="other"), dict(recipe_id=""), dict(peak_step_drift="nan"),
                      dict(max_protected_logit_drift="0.1"), dict(protected_top1_changes="1"), dict(steps="4")]:
            with self.assertRaises(ValueError):
                factors(self.parent, self.child, self.fit | patch, self.data, 3, 1)
        changed = seal(self.child[:-36]+struct.pack("<f", 2.))
        with self.assertRaises(ValueError):
            factors(self.parent, changed, self.fit | dict(adapter_id=changed[-32:].hex()), self.data, 3, 1)
        with self.assertRaises(ValueError):
            factors(self.parent, self.child, self.fit, self.data+"\n", 3, 1)

    def test_score_guards(self):
        lines = ["row position adapter target predicted nll piece_hex"]
        for i,target in enumerate([3,2]):
            for j,adapter in enumerate(["base", self.fit["parent_id"], self.fit["adapter_id"]]):
                nll = 1 if i or j==2 else 2
                lines.append(f"{i}\t1\t{adapter}\t{target}\t{target}\t{nll}\t61")
        rows = [[1,2,3], [1,3,2]]
        self.assertEqual(rescore("\n".join(lines), rows, 1, self.fit, 4), ([2.,1.],0.))
        for col, replacement in [(0,"0"), (2,"different"), (4,"1"), (5,"nan"), (5,"1.01")]:
            changed = lines[-1].split("\t")
            changed[col] = replacement
            with self.assertRaises(ValueError):
                rescore("\n".join(lines[:-1]+["\t".join(changed)]), rows, 1, self.fit, 4)
