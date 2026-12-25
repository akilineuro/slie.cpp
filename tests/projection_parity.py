"""Offline graph-selected FP32 coordinate round trip on pinned Stories15M."""

import json
import subprocess
import sys
import tempfile
from pathlib import Path

import mlx.core as mx
import numpy as np
from pretrained_parity import PINS, logits, source, verify
from slie_cpp.evaluation.engine import sha
from slie_cpp.internal_debug import load_decoder


def run(build, root, tmp):
    verify(root)
    mx.set_default_device(mx.cpu)
    model = root / "stories15M.gguf"
    net, _ = load_decoder(model, tmp, build, analysis=True)
    weights = source(root / "stories15M.bin")
    prompt = [1, 9038, 2501, 263, 931, 29892, 9038, 2501, 263, 931]
    before = logits(weights, prompt)
    winner = int(before.argmax())
    gradients = mx.grad(lambda w: net.logits(w, prompt)[winner])(net.candidates)
    assert set(gradients) == set(net.graph.candidates) and len(gradients) == 42
    layout = subprocess.check_output(
        [build / "slie", "inspect", model, "--tensors"], text=True
    )
    offsets = {
        fields[0]: int(fields[4])
        for fields in (line.split() for line in layout.splitlines()[1:])
    }
    expected = bytearray(model.read_bytes())
    edits = []
    for name, gradient in gradients.items():
        grad = np.asarray(gradient)
        assert grad.shape == weights[name].shape and np.isfinite(grad).all()
        index = int(abs(grad).argmax())
        assert grad.flat[index] != 0
        delta = np.copysign(np.float32(0.0001), grad.flat[index])
        edits.append(f"{name} {index} {float(delta):.9g}")
        value = np.float32(weights[name].flat[index]) + delta
        weights[name].flat[index] = value
        pos = offsets[name] + 4 * index
        expected[pos : pos + 4] = value.tobytes()
    plan = tmp / "plan"
    plan.write_text(
        f"SLIE_F32_V1 {PINS[model.name]} {len(edits)}\n" + "\n".join(edits) + "\n"
    )
    candidate = tmp / "candidate.gguf"
    digest = subprocess.check_output(
        [build / "slie-attention-weights", model, plan, candidate, "--offline-f32"],
        text=True,
    ).strip()
    assert digest == sha(candidate) != PINS[model.name]
    assert candidate.read_bytes() == expected
    reloaded, _ = load_decoder(candidate, tmp, build, analysis=True)
    assert set(reloaded.w) == set(weights)
    for name, tensor in weights.items():
        np.testing.assert_array_equal(np.asarray(reloaded.w[name]), tensor)
    output = tmp / "rows"
    subprocess.run(
        [build / "check_token_model", candidate, output], check=True, timeout=90
    )
    rows = np.fromfile(output, "<f4").reshape(12, 32000)
    subprocess.run([build / "check_token_model", model, output], check=True, timeout=90)
    base_rows = np.fromfile(output, "<f4").reshape(rows.shape)
    full = [(i * 883 + 7) % 32000 for i in range(128)]
    prompts = [[1]]
    for _ in range(5):
        prompts.append(prompt)
        prompt = prompt + [int(logits(weights, prompt).argmax())]
    prompts.extend(
        [
            [1, 9038, 2501],
            [1, 5, 7, 22],
            full,
            full[:33],
            full[:32] + [31999],
            full[:32] + [31999],
        ]
    )
    errors = []
    for tokens, row in zip(prompts, rows, strict=True):
        ref = logits(weights, tokens)
        llama = np.frombuffer(
            subprocess.check_output(
                [build / "reference_logits", candidate, *map(str, tokens)], timeout=90
            ),
            "<f4",
        )
        assert llama.shape == row.shape == ref.shape
        errors.append([float(np.max(abs(ref - other))) for other in (row, llama)])
        assert row.argmax() == ref.argmax() == llama.argmax()
    assert np.max(errors) < 2e-4
    # Only compare greedy follow-ups while the preceding generated tokens agree.
    matched = int(np.count_nonzero(base_rows.argmax(axis=1) == rows.argmax(axis=1)))
    assert np.array_equal(base_rows[1:5].argmax(axis=1), rows[1:5].argmax(axis=1))
    change = float(rows[1, winner] - base_rows[1, winner])
    assert change > 2e-4
    verify(root)
    return {
        "parent": PINS[model.name],
        "candidate": digest,
        "edits": len(edits),
        "tensors": len(weights),
        "logits": rows.size,
        "matching_top_tokens": matched,
        "rows": len(rows),
        "max_native_shift": float(np.max(abs(rows - base_rows))),
        "winning_logit_change": change,
        "max_native_error": max(x[0] for x in errors),
        "max_llama_error": max(x[1] for x in errors),
        "shared_vs_isolated": float(np.max(abs(rows[-1] - rows[-2]))),
    }


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as folder:
        print(
            json.dumps(
                run(Path(sys.argv[1]), Path(sys.argv[2]), Path(folder)), indent=2
            )
        )
