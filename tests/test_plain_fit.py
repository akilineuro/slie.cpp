import hashlib
import struct
import unittest

from experiments import plain_validation as trial
from experiments.plain_fit import validate


def seal(blob):
    return blob+hashlib.sha256(blob).digest()


class PlainTests(unittest.TestCase):
    def test_two_disjoint_confirmation_banks(self):
        groups = [trial.fixtures(flag) for flag in (False,True)]
        names = set()
        args = set()
        for cohort,n in zip(groups,(16,8)):
            self.assertEqual(set(cohort),set(trial.gate.GROUPS))
            for label,rows in cohort.items():
                self.assertEqual(len(rows),n)
                self.assertEqual([r["target"] for r in rows],
                                 list(("&&&&||||" if label.endswith("_controls") else "^"*8)*(n//8)))
                for row in rows:
                    self.assertNotIn(row["name"],names)
                    names.add(row["name"])
            new = {row["prompt"].split("(",1)[1].split(")",1)[0]
                   for rows in cohort.values() for row in rows}
            self.assertFalse(args & new)
            args.update(new)
        self.assertEqual(len(names),144)

    def test_parent_is_immutable_except_one_projection(self):
        prefix = b"SLIEGAT1"+struct.pack("<IIIf",3,4,3,3.)+bytes(96)
        weights = struct.pack("<21f",1,-1,0,-1,1,0,2,3,4,0,-1,0,0,0,1,1,0,0,0,0,0)
        parent = seal(prefix+weights+struct.pack("<If",2,.1))
        child = bytearray(parent[:-32])
        child[88:120] = parent[-32:]
        with self.assertRaises(ValueError):
            validate(parent,seal(child),1)
        struct.pack_into("<f",child,144,5.)
        self.assertEqual(validate(parent,seal(child),1),2)
        for invalid in (b"",parent[:-1],seal(parent[:-33]),bytes(1)+parent[1:]):
            with self.assertRaisesRegex(ValueError,"parent"):
                validate(invalid,seal(child),1)
        for offset in (0,24,88,120,156,len(child)-1):
            changed = child.copy()
            changed[offset] ^= 1
            with self.assertRaises(ValueError):
                validate(parent,seal(changed),1)
        with self.assertRaises(ValueError):
            validate(parent,seal(child),4)
