import unittest
import xml.etree.ElementTree as ET
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from scripts.check_backend import run, suite, verify


def report(backend):
    main, required = suite(backend)
    root = ET.Element("testsuite")
    for name in sorted(required):
        case = ET.SubElement(root, "testcase", name=name, status="run")
        if name == main:
            device = "Apple GPU" if backend == "metal" else backend
            rows = (
                ["CPU vs Metal RMSE 1.2e-05 top 1 vs 1"] * 30
                if backend == "metal"
                else ["logits 151936 max 0.004 rms 0.001 argmax 1 1"] * 4
            )
            ET.SubElement(case, "system-out").text = "\n".join([device, *rows])
    return root


class BackendEvidence(unittest.TestCase):
    def test_tensor_dispatches(self):
        root = ET.Element("testsuite")
        for mode in ("fp32", "fp16", "bf16"):
            case = ET.SubElement(
                root, "testcase", name=f"qwen_paged_tensor_{mode}", status="run"
            )
            a, b = "120 24 24 0 0 0", "0 0 0 24 0 0"
            if mode == "fp32":
                a = b = "0 0 0 0 0 24"
            output = ET.SubElement(case, "system-out")
            output.text = f"{mode} fp32 4 {a}\n{mode} fp32 8 {a}\n{mode} int4 4 {b}\n{mode} int4 8 {b}"
        with self.assertRaises(ValueError):
            verify("metal-tensor", root)
        for baseline in root:
            out = baseline.find("system-out")
            out.text = "\n".join(line + " wide=0" for line in out.text.splitlines())
        for mode in ("fp16", "bf16"):
            case = ET.SubElement(
                root, "testcase", name=f"qwen_paged_wide_gate_{mode}", status="run"
            )
            output = ET.SubElement(case, "system-out")
            output.text = "\n".join(
                f"{mode} {kv} {pages} {counts}"
                for kv, counts in (("fp32", "120 24 24 0 0 0 wide=24"), ("int4", "0 0 0 24 0 0 wide=0"))
                for pages in (4, 8)
            )
        self.assertEqual(len(verify("metal-tensor", root)), 20)
        valid = output.text
        for wrong in (
            "",
            valid.replace("120", "0"),
            valid.replace("wide=24", "wide=0"),
            valid.replace("wide=0", "wide=24"),
            valid.replace("bf16", "fp16"),
            valid.replace("int4", "fp32"),
            valid.replace(" 8 ", " 4 "),
            valid + "\nextra",
        ):
            output.text = wrong
            with self.assertRaises(ValueError):
                verify("metal-tensor", root)
        output.text = valid
        case.set("status", "notrun")
        with self.assertRaises(ValueError):
            verify("metal-tensor", root)

    @patch.dict("os.environ", PYTHONOPTIMIZE="1")
    def test_optimized_python(self):
        with self.assertRaisesRegex(ValueError, "assertions"):
            run(None, "host-check")

    @patch.dict("os.environ", PYTHONOPTIMIZE="")
    @patch("scripts.check_backend.subprocess.check_output")
    def test_incomplete_configuration(self, inventory):
        inventory.return_value = (
            b'{"tests":[{"name":"discrete_device_formats","command":["check"]}]}'
        )
        with TemporaryDirectory() as tmp:
            build = Path(tmp)
            (build / "CMakeCache.txt").write_text("SLIE_CUDA:BOOL=ON\n")
            with self.assertRaisesRegex(ValueError, "disabled"):
                run(build, "hip")
            inventory.assert_not_called()
            with self.assertRaisesRegex(ValueError, "build all"):
                run(build, "cuda")

    def test_identity(self):
        for backend in ("host-check", "cuda", "hip"):
            self.assertEqual(verify(backend, report(backend))[0], backend)
        for wrong in ("host-check", "hip"):
            with self.assertRaises(ValueError):
                verify("cuda", report(wrong))

    def test_incomplete(self):
        for status in ("skipped", "failure", "error"):
            root = report("cuda")
            ET.SubElement(root[0], status)
            with self.assertRaises(ValueError):
                verify("cuda", root)
        root = report("cuda")
        root[0].set("status", "notrun")
        with self.assertRaises(ValueError):
            verify("cuda", root)
        root.remove(root[0])
        with self.assertRaises(ValueError):
            verify("cuda", root)
        root.append(root[0])
        with self.assertRaises(ValueError):
            verify("cuda", root)

    def test_complete_numerical_results(self):
        for backend in ("metal", "host-check", "cuda", "hip"):
            root = report(backend)
            lines = verify(backend, root)
            self.assertEqual(len(lines), 31 if backend == "metal" else 5)
            for bad in (lines[:-1], lines[1:], lines + lines[-1:], [""] + lines[1:]):
                root.find(".//system-out").text = "\n".join(bad)
                with self.subTest(backend=backend), self.assertRaises(ValueError):
                    verify(backend, root)

    def test_numerical_limits(self):
        for backend, bad_rows in {
            "metal": [
                "CPU vs Metal RMSE " + tail
                for tail in (
                    "nan top 1 vs 1",
                    "inf top 1 vs 1",
                    "0.005 top 1 vs 1",
                    "-1 top 1 vs 1",
                    "0 top 1 vs 2",
                    "0 top 151936 vs 151936",
                    "0",
                )
            ],
            "cuda": [
                "logits 151936 max " + tail
                for tail in (
                    "nan rms 0 argmax 1 1",
                    "0.01 rms 0 argmax 1 1",
                    "0.003 rms 0.002 argmax 1 1",
                    "0 rms nan argmax 1 1",
                    "0 rms 0 argmax 1 2",
                    "0 rms 0 argmax 151936 151936",
                    "0 rms 0.001 argmax 1 1",
                    "-1 rms 0 argmax 1 1",
                    "0",
                )
            ],
        }.items():
            for row in bad_rows:
                root = report(backend)
                out = root.find(".//system-out")
                lines = out.text.splitlines()
                lines[2] = row
                out.text = "\n".join(lines)
                with self.subTest(row=row), self.assertRaises(ValueError):
                    verify(backend, root)
