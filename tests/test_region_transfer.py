from copy import deepcopy
import unittest

from experiments.audit_region_transfer import checks
from experiments.region_transfer import (ContractScope, SCOPE, PAIRS, assess, groups, select)
from experiments.scoped_release import banks, FRESH, continuation


class TransferTests(unittest.TestCase):
    def test_changed_operands_require_new_contracts(self):
        tasks = groups()
        model,digest = "1"*64,"2"*64
        known = {t.prompt for spec in (banks(),banks(FRESH)) for batch in spec.values() for t in batch}
        old = ContractScope.from_prompts(model,digest,SCOPE,[t.prompt for t in tasks["original"][:3]])
        table = ContractScope.from_prompts(model,digest,SCOPE,
                 [t.prompt for k in PAIRS for t in tasks[k][:3]])
        self.assertEqual(len(table.keys),15)
        for label,batch in tasks.items():
            self.assertFalse(known.intersection(t.prompt for t in batch))
            self.assertEqual(select(table,model,digest,2,label,batch),
                             2 if label in PAIRS else 0)
            if label in PAIRS and label!="original":
                with self.assertRaises(ValueError):
                    select(old,model,digest,2,label,batch)

    def test_probe_bytes_and_semantic_proof_are_independent(self):
        batch = groups()["original"][:3]
        entry = dict(rows={},traces={})
        ids = {}
        for i,t in enumerate(batch):
            ids[t.name] = [1,99,1,2]
            expected = continuation(t)
            line = expected.replace("&","|") if i==1 else expected
            parts = [line[:9],line[9:]+("\n" if i==0 else "")]
            entry["traces"][t.name] = [[j,s.encode().hex(),None] for j,s in enumerate(parts,1)]
            entry["rows"][t.name] = dict(line=line[:-1],ended=True,tokens=2,ok=i!=1)
        self.assertEqual(assess("original",batch,entry,entry)["base"],2)
        totals = checks(batch,ids,entry)
        self.assertEqual(totals["first_unverified"],1)
        self.assertEqual(totals["exact_correct"],1)
        self.assertEqual(totals["lf_correct"],2)
        self.assertEqual(totals["lf_unverified"],0)
        changed = deepcopy(entry)
        changed["traces"][batch[0].name][0][0] += 1
        with self.assertRaisesRegex(ValueError,"arithmetic trace"):
            assess("original_controls",batch,entry,changed)
