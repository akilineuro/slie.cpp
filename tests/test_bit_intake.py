import sys
import tempfile
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "python"))
from slie_cpp import _checkpoint_stamp
from slie_cpp.deployment import Deployment
from slie_cpp.intake import BitSkill, _verify

AND = b" incoming_mask & outgoing_mask\n"
XOR = b" incoming_mask ^ outgoing_mask\n"
TOKENS = b"10 20\n10 20 30 40\n"


class Intake(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name)/"checkpoint"
        self.path.write_bytes(b"fixture")
        engine = SimpleNamespace(repair_bytes=lambda ids: b"fixture", _checkpoint_stamp=_checkpoint_stamp(self.path),
                                 _checkpoint_path=self.path, _handle=1)
        self.d = Deployment(engine, "private", mode="observe", shared=True)
        self.options = dict(scope="private", expires=time.time()+120, consent=True, shared_consent=True)
        mock = patch("slie_cpp.intake._run")
        self.run = mock.start()
        self.addCleanup(mock.stop)

    def collect(self, skill=BitSkill.EXCLUSIVE, **changes):
        return self.d.collect_bit_skill(skill, "cli", **{**self.options, **changes})

    def test_snapshot_high_bit_witness(self):
        masked = b" (earlier ^ later) & 0xFFFFFFFF\n"
        self.run.side_effect = [masked,masked,TOKENS]
        key = self.collect(snapshots=True)
        first,full = [bytes.fromhex(x.decode()) for x in self.run.call_args.args[1].splitlines()]
        self.assertTrue(first.startswith(b"def audit_bits(earlier, later)"))
        self.assertEqual(full,first+b" earlier ^ later\n")
        self.assertNotIn(b"0xFFFFFFFF",full)
        self.assertNotIn("0xFFFFFFFF",str(self.d.audit()))
        self.assertTrue(self.d._records[key].verified)
        self.assertFalse(self.d._pending)

    def test_snapshot_rejects_noise_and_equivalent_answers(self):
        for value in (1,"secret",None):
            with self.assertRaises(ValueError):
                self.collect(snapshots=value)
        self.run.assert_not_called()
        for raw in (b" (earlier | later) & ~(earlier & later)\n",
                    b" earlier ^ later\n",b" earlier & later # password\n",
                    b" int(earlier)\n",b" earlier | password\n",b" earlier & later",
                    b" earlier & later; print(1)\n",b" (earlier << 1) ^ later\n"):
            self.run.return_value = raw
            with self.assertRaises(ValueError) as rejected:
                self.collect(snapshots=True)
            self.assertNotIn("password",str((rejected.exception,self.d.audit())))
        self.run.side_effect = [b" earlier & later\n",b" earlier | later\n"]
        with self.assertRaisesRegex(ValueError,"unstable"):
            self.collect(snapshots=True)
        self.assertFalse(self.d._records)

    def test_scope_and_permission_before_probe(self):
        for changes in (dict(scope="other"), dict(expires=0), dict(expires=float("nan")),
                        dict(consent=1), dict(shared_consent=False)):
            with self.assertRaises(PermissionError):
                self.collect(**changes)
        for mode, paused in (("off", False), ("auto", True)):
            self.d.configure(mode, paused=paused)
            with self.assertRaises(PermissionError):
                self.collect()
        self.run.assert_not_called()

    def test_checkpoint_replaced(self):
        self.path.unlink()
        self.path.write_bytes(b"replacement")
        with self.assertRaises(PermissionError):
            self.collect()
        self.run.assert_not_called()

    def test_no_raw_text_or_answer_in_audit(self):
        secret = "password=synthetic-test-value"
        with self.assertRaises(ValueError) as caught:
            self.collect(secret)
        self.run.assert_not_called()
        self.run.return_value = secret.encode()+b"\n"
        with self.assertRaises(ValueError) as output:
            self.collect()
        self.assertNotIn(secret, str((caught.exception, output.exception, self.d.audit())))
        self.assertFalse(self.d._records)

    def test_invalid_evidence(self):
        for response in ([AND.rstrip()], [AND, XOR], [XOR, XOR], [AND, AND, b"1\n"],
                         [AND, AND, b"1\n2 3\n"], [AND, AND, b"1\n1 -2\n"]):
            self.run.side_effect = response
            with self.assertRaises(ValueError):
                self.collect()
        self.assertFalse(self.d._records)

    def test_revocation_during_last_step(self):
        def respond(args, *rest):
            if args[1] == "generate":
                return AND
            self.d.configure("off")
            self.d.configure("observe")
            return TOKENS
        self.run.side_effect = respond
        with self.assertRaises(PermissionError):
            self.collect()
        self.assertFalse(self.d._records)

    def test_truth_tables(self):
        for skill, op in zip(BitSkill, "^&|"):
            for candidate in "^&|":
                if candidate == op:
                    with self.assertRaises(ValueError):
                        _verify(skill, op, candidate)
                else:
                    _verify(skill, op, candidate)
                    with self.assertRaises(ValueError):
                        _verify(skill, candidate, op)

    def test_only_synthetic_target_and_deduplication(self):
        self.run.side_effect = [AND, AND, TOKENS]*2
        key = self.collect()
        first, full = [bytes.fromhex(x.decode()) for x in self.run.call_args.args[1].splitlines()]
        self.assertTrue(first.endswith(b"    return"))
        self.assertEqual(full, first+XOR)
        self.assertEqual(self.d._records[key].ids, (10, 20, 30, 40))
        self.assertFalse(self.d._pending)
        with self.assertRaises(ValueError):
            self.collect()
        self.assertEqual(len(self.d._records), 1)
