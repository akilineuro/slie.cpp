"""Exercise the same offline step on two layouts and replay the frozen Stories15M edit."""

import json
import subprocess
import sys
import tempfile
from pathlib import Path

import mlx.core as mx
import numpy as np
from dense_fixture import fixture as llama
from gguf_fixture import fixture as qwen
from slie_cpp.evaluation.engine import sha
from slie_cpp.internal_debug import load_decoder
from slie_cpp.offline_step import fit


def run(build, archive):
    mx.set_default_device(mx.cpu)
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        for arch, data in [("qwen2", qwen(tied=True)), ("llama", llama())]:
            model = root / (arch + ".gguf")
            model.write_bytes(data)
            dest = root / arch
            result = fit(
                model, sha(model), build, dest, [([0, 1], 0)], budget=10, radius=0.001
            )
            assert result["architecture"] == arch and model.read_bytes() == data
            after, _ = load_decoder(dest / "candidate.gguf", root, build, analysis=True)
            z = np.asarray(after.logits({}, [0, 1]))
            loss = float(np.logaddexp.reduce(z) - z[0])
            assert loss < result["loss"]
            print(arch, "fixture", result["loss"], loss)
        model = Path("models/qwen.gguf")
        for parent, msg in [(sha(model), "FP32"), ("0" * 64, "parent")]:
            try:
                fit(
                    model,
                    parent,
                    build,
                    root / "refused",
                    [([0], 0)],
                    budget=1,
                    radius=0.001,
                )
            except ValueError as e:
                assert msg in str(e)
            else:
                raise AssertionError("unsupported source accepted")
        assert not (root / "refused").exists()
        prompt = b"1 2 3\n"
        for args in ([], ["0"]):
            data = subprocess.check_output(
                [build / "slie-logit-probe", model, *args], input=prompt
            )
            assert data and np.isfinite(np.frombuffer(data, "<f4")).all()
        print(
            "Qwen quantized training and wrong parent denied, Q8 probe and trace passed"
        )
        original = Path("runs/pretrained-07/stories15M.gguf")
        report = json.loads((archive / "report.json").read_text())
        plan = archive / "plan.txt"
        assert sha(plan) == report["plan"] and sha(original) == report["parent"]
        candidate = root / "replayed.gguf"
        subprocess.check_output(
            [
                build / "slie-attention-weights",
                original,
                plan,
                candidate,
                "--offline-f32",
            ]
        )
        assert sha(candidate) == report["candidate"]
        bank = json.loads((archive / "protocol.json").read_text())["bank"]
        data = "".join(" ".join(map(str, ids)) + "\n" for _, ids, _ in bank).encode()
        for model, label in [(original, "before"), (candidate, "after")]:
            expected = json.loads((archive / (label + ".json")).read_text())
            raw = subprocess.check_output(
                [build / "slie-logit-probe", model, "--dense-pair"], input=data
            )
            pairs = np.frombuffer(raw, "<f4").reshape(len(bank), 2, -1)
            for (shared, cold), row in zip(pairs, expected, strict=True):
                np.testing.assert_array_equal(shared, cold)
                assert cold.argmax() == row["top"]
                loss = (
                    np.logaddexp.reduce(cold.astype(np.float64)) - cold[row["target"]]
                )
                np.testing.assert_allclose(loss, row["loss"], rtol=0, atol=1e-6)
        print("Reconstructed candidate digest and native paired losses verified")


if __name__ == "__main__":
    run(*map(Path, sys.argv[1:]))
