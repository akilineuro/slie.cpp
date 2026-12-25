import unittest
from slie_cpp.evaluation.conversion import attribution


def result(candidate, passed):
    def comparisons():
        return {role:{mode:{group:[[False,passed],[True,True]]
                            for group in ("repair","retention","held_out")}
                      for mode in ("plain","catalog")} for role in ("original","parent")}
    return dict(models=dict(original="o",parent="p",candidate=candidate),inputs="i",
                comparisons=comparisons(),first_token=comparisons())


class ConversionAttribution(unittest.TestCase):
    def check(self,zero):
        return attribution(result("e",True),zero,parent="p",candidate="e",control="z",inputs="i")

    def test_one_cached_conversion_gain_does_not_count(self):
        zero = result("z",False)
        self.assertTrue(self.check(zero)["sufficient"])
        for role in ("original","parent"):
            zero["comparisons"][role]["catalog"]["held_out"][0][1] = True
        report = self.check(zero)
        self.assertFalse(report["sufficient"])
        self.assertEqual(report["levels"]["comparisons"]["catalog"]["held_out"],
                         dict(gained=1,conversion_matched=1,credited=0,lost=0))

    def test_reject_mismatched_controls(self):
        for field in ("inputs","parent","candidate","original","first_token","rows","reference"):
            zero = result("z",False)
            if field=="inputs":
                zero[field]="changed"
            elif field=="first_token":
                del zero[field]
            elif field=="rows":
                zero["comparisons"]["parent"]["plain"]["repair"].pop()
            elif field=="reference":
                zero["first_token"]["parent"]["plain"]["held_out"][0][0]=True
            else:
                zero["models"][field]="changed"
            with self.assertRaises(ValueError):
                self.check(zero)

    def test_worker_uses_verified_control_and_rejects_changed_digest(self):
        from contextlib import nullcontext
        from hashlib import sha256
        from pathlib import Path
        from tempfile import TemporaryDirectory
        from types import SimpleNamespace
        from unittest.mock import Mock, patch
        from slie_cpp.checkpoint_worker import CheckpointWorker, EvidenceRejected
        from slie_cpp.evaluation.engine import sha
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            candidate,control = root/"candidate",root/"control"
            candidate.write_bytes(b"edit")
            control.write_bytes(b"conversion")
            (root/"edits").mkdir()
            (root/"edits"/"a.weight.bin").write_bytes(bytes(4))
            e,z = sha(candidate),sha(control)
            worker = SimpleNamespace(last_conversion=dict(parent="p",candidate=e,control=z),
                model=root/"parent", parent="p", manifest=b"manifest", build=root)
            edit,zero = result(e,True),result(z,False)
            edit["inputs"] = zero["inputs"] = sha256(worker.manifest).hexdigest()
            panel = Mock()
            panel.measure.return_value = zero
            authorize = Mock()
            with patch("slie_cpp.conversion_audit.conversion_control",
                       side_effect=lambda *args:nullcontext((control,z))) as create:
                report = CheckpointWorker._conversion_credit(worker,panel,edit,candidate,e,authorize)
                self.assertTrue(report["sufficient"])
                create.assert_called_once_with(worker.model,{"a.weight":4},root,root)
                worker.last_conversion["control"]="changed"
                with self.assertRaises(EvidenceRejected):
                    CheckpointWorker._conversion_credit(worker,panel,edit,candidate,e,authorize)
                panel.measure.assert_called_once()
