import copy
import hashlib
import json
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from experiments import audit_probe_spacing as audit


def trial(spacing):
    names = [t.name for t in audit.banks(audit.FRESH)["fit"][:8]]
    rows = [dict(i=i, name=names[i%8], began=i*10, version=i<84,
                 times=[i*10+j*10 for j in range(1,7)]) for i in range(audit.TOTAL)]
    starts = [dict(index=i, ms=375+i*50, tick=70+i*(6+spacing)) for i in range(9)]
    return dict(clients=rows, starts=starts, suite_ms=375, fault_ms=833,
                rollback=dict(ms=835, pinned=6, admitted=84),
                stats=dict(version=audit.BASE, quality_passed=1, quality_failed=1,
                           rollbacks=1, active=0, queued=0, quality_pending=0, resident=0, reserved=0),
                audit=[[0,0,0,"quality-mismatch"]])


class AuditSpacing(unittest.TestCase):
    def test_trace_integrity(self):
        data = trial(2)
        self.assertEqual(len(audit.validate(data,2)),audit.TOTAL)
        for path,value in [
            (("clients",4,"i"),3), (("clients",4,"began"),float("nan")),
            (("clients",4,"times",1),"slow"), (("clients",83,"version"),False),
            (("starts",4,"tick"),101), (("fault_ms",),836),
            (("rollback","pinned"),5), (("stats","reserved"),1),
        ]:
            with self.subTest(path=path), self.assertRaises(ValueError):
                altered = copy.deepcopy(data)
                target = altered
                for key in path[:-1]:
                    target = target[key]
                target[path[-1]] = value
                audit.validate(altered,2)

    def test_matched_arms(self):
        with tempfile.TemporaryDirectory() as root:
            folders = [Path(root)/str(s) for s in (0,2)]
            digest = hashlib.sha256(b"weights").digest()
            for f in folders:
                f.mkdir()
                (f/"local.slie").write_bytes(b"weights"+digest)
                for name,record in [
                    ("training",{}), ("evaluation",{}), ("nll-gains-global",{}),
                    ("protocol",dict(interval=audit.INTERVAL, timeout_ms=audit.TIMEOUT_MS, spacing=int(f.name))),
                    ("traffic",trial(int(f.name))), ("evidence",dict(evidence=dict(digest=digest.hex()))),
                ]:
                    (f/(name+".json")).write_text(json.dumps(record))
            self.assertEqual(audit.compare(folders)["matched"],46)
            with self.assertRaisesRegex(ValueError,"workload"):
                audit.compare(folders[::-1])
            (folders[1]/"local.slie").write_bytes(b"modified"+digest)
            with self.assertRaisesRegex(ValueError,"adapter"):
                audit.compare(folders)

    def test_timed_scope_and_pins(self):
        data = trial(2)
        tasks = audit.workload(True)
        for r in data["clients"]:
            r["name"] = tasks[r["i"]%16].name
            r["version"] = r["version"] and r["i"]%2==0
            r["began"] *= 4
            r["times"] = [v*4 for v in r["times"]]
        for probe in data["starts"]:
            probe["ms"] *= 4
        data["suite_ms"] *= 4
        data["fault_ms"] *= 4
        data["rollback"]["ms"] *= 4
        self.assertEqual(sum(r["version"] for r in audit.validate(data,2,mixed=True)),42)
        for index in (0,1,84):
            bad = copy.deepcopy(data)
            bad["clients"][index]["version"] = not bad["clients"][index]["version"]
            with self.assertRaises(ValueError):
                audit.validate(bad,2,mixed=True)
        data["suite_ms"] = 100
        with self.assertRaisesRegex(ValueError,"timed"):
            audit.validate(data,2,mixed=True)
