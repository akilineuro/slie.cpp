"""Audit a small synthetic result without requiring a checkpoint."""
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import tempfile
import unittest

from experiments.audit_projection import BANKS, POLICY, REPLAY, audit, gate


class ProjectionAudit(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.path = Path(directory.name)
        names = ["replay","projection"]
        config = dict(policy=POLICY, epochs=24, seed=42, backend="cpu-q8-fp32",
                      replay=list(map(asdict, REPLAY)), conditions=names,
                      banks={k:{s:list(map(asdict, v)) for s,v in b.items()} for k,b in BANKS.items()})
        (self.path/"protocol.json").write_text(json.dumps(config))
        self.report = dict(repairs=[c.name for c in BANKS["original"]["train"]], conditions={})

        def row(c):
            ok = c.target!="^"
            return dict(case=c.name, base=dict(prediction=c.target if ok else "", ok=ok, nll=1.),
                        candidate=dict(prediction=c.target, ok=True, nll=1. if ok else .5))

        for index,name in enumerate(names):
            data = bytearray(120+16*(896+151936))
            data[:8] = b"SLIEOUT1"
            data[56] = index
            digest = hashlib.sha256(data).digest()
            (self.path/(name+".slie")).write_bytes(data+digest)
            train = dict(adapter_id=digest.hex(),recipe_id=data[56:88].hex(),parent_id="0"*64,
                         examples=18, targets=8 if index else 18, steps=24, training_nll=.5,initial_nll=1.)
            if index:
                train.update(max_protected_logit_drift=0.,protected_targets=10)
            item = dict(training=train, base_sha256="0"*64, banks={}, anchors=list(map(row, REPLAY)),
                        decision="offline checks passed")
            self.report["conditions"][name] = item
            for label,fixtures in BANKS.items():
                rows = {k:list(map(row,v)) for k,v in fixtures.items()}
                summary, failures = gate(rows,fixtures)
                item["banks"][label] = dict(measurements=rows, summary=summary, failures=failures)

    def check_report(self):
        (self.path/"results.json").write_text(json.dumps(self.report))
        return audit(self.path)

    def test_valid_and_drift(self):
        self.assertEqual(self.check_report()["projection"], "offline checks passed")
        self.report["conditions"]["projection"]["anchors"][0]["candidate"]["nll"] += .05
        with self.assertRaisesRegex(ValueError,"drift"):
            self.check_report()

    def test_missing_bank(self):
        self.report["conditions"]["replay"]["banks"].pop("additional")
        with self.assertRaisesRegex(ValueError,"missing evaluation"):
            self.check_report()

    def test_wrong_artifact(self):
        (self.path/"replay.slie").write_bytes((self.path/"projection.slie").read_bytes())
        with self.assertRaisesRegex(ValueError,"artifact mismatch"):
            self.check_report()
