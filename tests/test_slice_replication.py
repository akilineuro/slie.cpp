import copy
import hashlib
from pathlib import Path
import sys
import unittest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from experiments.slice_replication import (ALL,NEW,check_rules,passed,gate,GROUPS,q)
from experiments.audit_slice_replication import bind


class ReplicationTests(unittest.TestCase):
    def test_domain(self):
        check_rules()
        self.assertEqual(len(ALL),70)
        self.assertEqual(len(set(map(q.prompt,ALL))),len(ALL))

    def test_gate(self):
        row={k:dict(gain=[],loss=[]) for k in GROUPS}
        row["reserved"]["gain"]=["front"]
        row["reworded"]["gain"]=["tail"]
        self.assertTrue(gate([row,row]))
        self.assertFalse(gate([row]))
        for name in GROUPS:
            bad=copy.deepcopy(row)
            bad[name]["loss"]=["x"]
            self.assertFalse(gate([row,bad]))
        for name in ("reserved","reworded"):
            bad=copy.deepcopy(row)
            bad[name]["gain"]=[]
            self.assertFalse(gate([bad,row]))

    def test_zero_is_included(self):
        t=next(t for t in NEW if t[0]=="end")
        def score(raw):
            return passed(t,{q.prompt(t):dict(raw=raw.hex())})
        self.assertFalse(score(b" rows + rows[-cut:]\n"))
        self.assertTrue(score(b" rows + rows[len(rows)-cut:]\n"))
        self.assertFalse(score(b" rows + rows[len(rows)-cut:]"))

    def test_seed_and_input_binding(self):
        body=b"example\n"
        recipe=hashlib.sha256(b"final-down-v1/log2/seed17\nno-loss-stop-v1\n"
                              b"shared-prefix-v1\nbatch-suffixes-v1\n"+body).digest()
        model=b"m"*32
        raw=b"SLIEFFN1"+bytes(16)+model+recipe+bytes(32)+b"weights"
        raw+=hashlib.sha256(raw).digest()
        info=dict(recipe_id=recipe.hex(),adapter_id=raw[-32:].hex())
        bind(raw,17,body,model.hex(),info)
        for data,seed,payload,checkpoint in ((raw,101,body,model),(raw,17,b"other",model),
                (raw,17,body,bytes(32)),(raw[:-1],17,body,model)):
            with self.assertRaises(ValueError):
                bind(data,seed,payload,checkpoint.hex(),info)
