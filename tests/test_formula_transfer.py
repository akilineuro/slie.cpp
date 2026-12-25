from pathlib import Path
import hashlib
import tempfile
import unittest
from unittest.mock import patch

from experiments.formula_fit import payload,verify,q
from experiments.formula_transfer import fresh
from experiments.formula_scores import references
from experiments.analyze_formula_transfer import compare


class FormulaTransfer(unittest.TestCase):
    def test_guard_positions(self):
        ids = {"t":[1,2],"ta":[1,2,3,4],"g":[5,6],"h":[7]}
        with patch("experiments.formula_fit.encode",return_value=ids):
            body,counts = payload(None,None,{"t":"a"},{"g":[8,9,10],"h":[11]})
            self.assertEqual(counts,{"span":2,"keep":4})
            self.assertEqual(body,b"keep 2 5 6 8 9\nkeep 1 7\nspan 2 1 2 3 4\n")
            with self.assertRaises(ValueError):
                payload(None,None,{"t":"a"},{"g":[]})
            body,counts = payload(None,None,{"t":"a"},{},body_only=True)
            self.assertEqual(body,b"span 2 1 2 3\n")
            self.assertEqual(counts,{"span":1,"keep":0})
            ids["ta"] = [1,2,3]
            with self.assertRaises(ValueError):
                payload(None,None,{"t":"a"},{},body_only=True)
            ids["ta"] = [1,3,4]
            with self.assertRaises(ValueError):
                payload(None,None,{"t":"a"},{})

    def test_integrity(self):
        body = b"test adapter"
        digest = hashlib.sha256(body).digest()
        info = dict(adapter_id=digest.hex(),parent_id=q.BASE,targets=63,protected_rows=60,
                    initial_nll=1,training_nll=.5,max_drift=0)
        counts = {"span":63,"keep":60}
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/"adapter"
            path.write_bytes(body+digest)
            verify(path,info,counts)
            for k,v in (("max_drift",1e-4),("training_nll",1),("training_nll",float("nan")),
                        ("protected_rows",80),("targets",64),("parent_id","other")):
                with self.assertRaises(ValueError):
                    verify(path,dict(info,**{k:v}),counts)
            path.write_bytes(b"broken"+digest)
            with self.assertRaises(ValueError):
                verify(path,info,counts)

    def test_references(self):
        groups = fresh()
        self.assertEqual([len(v) for v in groups.values()],[10,10,8,8])
        rows = list(references(dict(groups,repairs=[]),{}))
        self.assertEqual(len(set(p for _,p,_ in rows)),36)
        self.assertFalse(any("==" in p for _,p,_ in rows))

    def test_swapped_successes(self):
        group = fresh()["retention"][:2]
        p,r = map(q.prompt,group)
        def record(s):
            return {"raw":(s+"\n").encode().hex()}
        old = {p:record("amount + deposit"),r:record("initial + final")}
        new = {p:record("amount - deposit"),r:record("initial - final")}
        report = compare(group,old,new)
        self.assertEqual(report["wins"],["spent"])
        self.assertEqual(report["losses"],["pool"])
