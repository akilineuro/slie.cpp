"""Exercise the evidence collector with local fixture inventory and simulated CTest."""

import hashlib
import json
import tempfile
import unittest
import xml.etree.ElementTree as ET
from pathlib import Path
from unittest.mock import patch

from test_backend_evidence import report

from scripts.check_backend import _model_argument, run, suite


class Binding(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.model = self.root / "fixture.gguf"
        self.model.write_bytes(b"original")
        self.other = self.root / "other.gguf"
        self.other.write_bytes(b"unrelated")
        (self.root / "CMakeCache.txt").write_text("SLIE_METAL:BOOL=ON\n")
        self.tests = [
            {"name": "qwen_metal", "command": ["check_metal", str(self.model)]},
            {
                "name": "qwen_metal_pool",
                "command": ["check_metal_pool", str(self.model)],
            },
            {
                "name": "qwen_metal_pool_bf16_kv",
                "command": ["check_metal_pool", str(self.model), "bf16"],
            },
        ]

        for test in self.tests:
            target = self.root / test["command"][0]
            target.write_bytes(b"checker")
            test["command"][0] = str(target)
        self.marker = "SLIE Metal weights copied bytes=485452288"

    def exercise(self, change=lambda: None):
        def execute(args, **kwargs):
            self.assertEqual(kwargs["env"]["SLIE_METAL_BINDING_TRACE"], "1")
            root = report("metal")
            for case in root:
                out = case.find("system-out")
                if out is None:
                    out = ET.SubElement(case, "system-out")
                out.text = self.marker + "\n" + (out.text or "")
            ET.ElementTree(root).write(args[-1])
            change()

        with (
            patch.dict("os.environ", PYTHONOPTIMIZE="", SLIE_METAL_MAPPED_WEIGHTS="0"),
            patch(
                "scripts.check_backend.QWEN", hashlib.sha256(b"original").hexdigest()
            ),
            patch(
                "scripts.check_backend.subprocess.check_output",
                side_effect=lambda *_: json.dumps({"tests": self.tests}),
            ),
            patch("scripts.check_backend.subprocess.run", side_effect=execute),
            patch("builtins.print") as output,
        ):
            run(self.root, "metal")
            output.assert_called_once()
            data = json.loads(output.call_args.args[0])
            self.assertEqual(data["weights"]["mode"], "copied")
            self.assertEqual(len(data["artifacts_sha256"]), 2)
            self.assertEqual(set(data["artifacts_sha256"].values()),
                             {hashlib.sha256(b"checker").hexdigest()})

    def test_positive(self):
        self.exercise()

    def test_wrong_target(self):
        self.tests[0]["command"][0] = self.tests[1]["command"][0]
        with self.assertRaisesRegex(ValueError, "wrong or missing"):
            self.exercise()

    def test_target_changed(self):
        with self.assertRaisesRegex(ValueError, "changed during"):
            self.exercise(lambda: (self.root / "check_metal_pool").write_bytes(b"new"))

    def test_target_replaced(self):
        self.other.write_bytes(b"checker")
        with self.assertRaisesRegex(ValueError, "changed during"):
            self.exercise(lambda: self.other.replace(self.root / "check_metal"))

    def test_target_outside_build(self):
        external = self.root / "other" / "check_metal"
        external.parent.mkdir()
        external.write_bytes(b"checker")
        self.tests[0]["command"][0] = str(external)
        with self.assertRaisesRegex(ValueError, "wrong or missing"):
            self.exercise()

    def test_binding_evidence(self):
        marker = self.marker
        for row in ("", marker.replace("copied", "mapped"), marker[:-1], marker + "\n" + marker):
            self.marker = row
            with self.subTest(row=row), self.assertRaisesRegex(ValueError, "incorrect weight"):
                self.exercise()

    def test_pool_substitution(self):
        for i in (1, 2):
            with self.subTest(i=i), self.assertRaises(ValueError):
                self.tests[i]["command"][1] = str(self.other)
                self.exercise()
            self.tests[i]["command"][1] = str(self.model)

    def test_duplicate(self):
        self.tests.append(self.tests[0])
        with self.assertRaises(ValueError):
            self.exercise()

    def test_wrong_kv(self):
        self.tests[-1]["command"][-1] = "fp32"
        with self.assertRaises(ValueError):
            self.exercise()

    def test_model_changed(self):
        with self.assertRaises(ValueError):
            self.exercise(lambda: self.model.write_bytes(b"modified"))

    def test_model_replaced_with_identical_bytes(self):
        self.other.write_bytes(b"original")
        with self.assertRaises(ValueError):
            self.exercise(lambda: self.other.replace(self.model))

    def test_command_changed(self):
        with self.assertRaises(ValueError):
            self.exercise(
                lambda: self.tests[-1]["command"].__setitem__(1, str(self.other))
            )

    def test_discrete_roles(self):
        for backend in ("host-check", "cuda", "hip"):
            main, _ = suite(backend)
            cmd = ["python", "discrete_cli.py", "slie", "test", "fit", "model", backend]
            serve = [
                "cmake",
                "-E",
                "env",
                "SLIE_LIBRARY=test",
                "python",
                "discrete_serving.py",
                "slie",
                "fit",
                "model",
                backend,
            ]
            for suffix, argv in [
                ("_cli", cmd),
                ("_serving", serve),
                ("_serving", serve + ["--http"]),
            ]:
                with self.subTest(backend=backend, command=argv):
                    self.assertEqual(
                        _model_argument(backend, main + suffix, argv), "model"
                    )
                    with self.assertRaises(ValueError):
                        _model_argument(
                            backend,
                            main + suffix,
                            ["other" if x == backend else x for x in argv],
                        )
                    with self.assertRaises(ValueError):
                        _model_argument(backend, main + suffix, argv + ["model"])

    def test_tensor_compute(self):
        for mode in ("fp16", "fp32", "bf16"):
            name = "qwen_paged_tensor_" + mode
            value = "0" if mode == "fp32" else "1"
            cmd = [
                "cmake",
                "-E",
                "env",
                "SLIE_LIBRARY=test",
                "SLIE_METAL_COMPUTE=" + mode,
                *[
                    "SLIE_METAL_" + key + "=" + value
                    for key in ("FLASH", "TENSOR", "MATMUL")
                ],
                "python",
                "metal_paged_tensor.py",
                "model",
            ]
            self.assertEqual(_model_argument("metal-tensor", name, cmd), "model")
            if mode != "fp32":
                wide = "qwen_paged_wide_gate_" + mode
                enabled = cmd[:8] + ["SLIE_METAL_TENSOR_GATE_128=1"] + cmd[8:]
                self.assertEqual(_model_argument("metal-tensor", wide, enabled), "model")
                with self.assertRaises(ValueError):
                    _model_argument("metal-tensor", wide, cmd)
                with self.assertRaises(ValueError):
                    _model_argument("metal-tensor", name, enabled)
            for index in (4, 5, 6, 7):
                wrong = cmd.copy()
                wrong[index] = "different"
                with self.assertRaises(ValueError):
                    _model_argument("metal-tensor", name, wrong)
