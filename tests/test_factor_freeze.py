"""Adversarial input checks for the offline factor comparison."""
from hashlib import sha256
from pathlib import Path
import struct
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"experiments"))
from audit_factor_freeze import verify, scores


def seal(data):
    return data+sha256(data).digest()


class FactorAudit(unittest.TestCase):
    def test_rehashed_change_in_frozen_half(self):
        prefix = b"SLIEOUT1"+struct.pack("<IIIf",4,4,4,4.)+bytes(32)
        parent = seal(prefix+bytes(64+128))
        plain = "redirect-v1/distill-v1/kl0.02/top1/1/slie-fit-v1/q8/fp32/r4/a4/seed42/lr0.05/clip1/epochs3\n"
        payload = "1 2 3\n1 3 2\n"
        base = sha256((plain+payload).encode()).hexdigest()
        for arm in ("freeze-a","freeze-b"):
            pid = parent[-32:].hex()
            recipe = sha256(f"{arm}-v1/{pid}/{base}".encode()).digest()
            header = prefix+recipe+parent[-32:]
            modified = struct.pack("<f",1.)+bytes(60)
            parts = [bytes(64),modified] if arm=="freeze-a" else [modified,bytes(64)]
            child = seal(header+b"".join(parts))
            fit = dict(adapter_id=child[-32:].hex(), parent_id=pid,recipe_id=recipe.hex(),frozen_factor=arm[-1])
            self.assertEqual(verify(parent,child,fit,arm,payload,3,1),4)
            for bad in (seal(header+modified*2),seal(header+bytes(128)),seal(header+b"".join(parts[::-1]))):
                with self.assertRaises(ValueError):
                    verify(parent,bad,fit|dict(adapter_id=bad[-32:].hex()),arm,payload,3,1)
            with self.assertRaises(ValueError):
                verify(parent,child,fit,arm,payload,4,1)

    def test_rescore_paired(self):
        reports = {"parent":{"adapter_id":"p"},
                   "both":dict(adapter_id="q",training_nll="1",initial_nll="2",distilled_targets="1")}
        lines = ["row position adapter target predicted nll piece_hex"]
        for i, target in enumerate((2,3)):
            for label in ("base","p","q"):
                nll = 1 if label=="q" else 2
                lines.append(f"{i}\t1\t{label}\t{target}\t{target}\t{nll}\t61")
        def evaluate(lines):
            return scores("\n".join(lines),[[1,1,2],[1,2,3]],1,reports,4)
        self.assertEqual(evaluate(lines),{"parent":0.,"both":1.})
        for row,index,value in [(3,5,"1.1"),(6,4,"1"),(6,2,"p"),(5,5,"nan"),(4,4,"4")]:
            changed = lines.copy()
            fields = lines[row].split("\t")
            fields[index] = value
            changed[row] = "\t".join(fields)
            with self.assertRaises(ValueError):
                evaluate(changed)
