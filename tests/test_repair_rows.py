"""Negative checks for independent repair mask reconstruction and artifact validation."""
from hashlib import sha256
from pathlib import Path
import struct
import sys
import unittest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"experiments"))
from audit_repair_rows import masks, verify_rows


class MaskAudit(unittest.TestCase):
    def test_only_missed_repair_targets(self):
        rows = [[1,7,2,3],[1,8,3],[1,9,1]]
        text = ("header\n0\t1\tp\t2\t2\t1\t61\n0\t2\tp\t3\t3\t1\t61\n"
                "1\t1\tp\t3\t1\t1\t61\n2\t1\tp\t1\t2\t1\t61")
        self.assertEqual(masks(text,rows,2,"p"),dict(target={2,3},missed={3}))
        self.assertEqual(masks(text,rows,1,"p"),dict(target={2,3},missed=set()))
        for bad in (text.replace("0\t1\tp","0\t1\tq"),text+"\n"+text.splitlines()[1],
                    text.replace("0\t2\tp\t3","0\t2\tp\t2")):
            with self.assertRaises(ValueError):
                masks(bad,rows,2,"p")

    def test_rehashed_unselected_output(self):
        def seal(raw):
            return raw+sha256(raw).digest()
        prefix = b"SLIEOUT1"+struct.pack("<IIIf",4,4,4,4.)+bytes(32)
        parent = seal(prefix+bytes(64+128))
        pid = parent[-32:].hex()
        data = "1 1 2\n1 3 1\n"
        desc = "redirect-v1/distill-v1/kl0.02/top1/1/slie-fit-v1/q8/fp32/r4/a4/seed42/lr0.05/clip1/epochs3\n"
        original = sha256((desc+data).encode()).hexdigest()
        frozen = sha256(f"freeze-a-v1/{pid}/{original}".encode()).hexdigest()
        recipe = sha256(f"missed-rows-v1/{frozen}".encode()).digest()
        def check_at(*offsets):
            factors = bytearray(128)
            for offset in offsets:
                struct.pack_into("<f",factors,offset,1.)
            child = seal(prefix+recipe+parent[-32:]+factors)
            fit = dict(parent_id=pid,adapter_id=child[-32:].hex(),recipe_id=recipe.hex(),
                       frozen_factor="a",row_policy="missed",selected_rows="1")
            return verify_rows(parent,child,fit,"missed",{2},data,3,1)
        self.assertEqual(check_at(96,108),[2])
        for invalid in [(),(0,96),(96,112),(92,96),(64,)]:
            with self.assertRaises(ValueError):
                check_at(*invalid)
