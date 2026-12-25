"""Read-only cross-check of a pinned TinyStories GGUF against its llama2.c source."""

import json
import subprocess
import sys
from pathlib import Path

import mlx.core as mx
import numpy as np
from analysis_parity import reference
from slie_cpp.evaluation.engine import sha
from slie_cpp.internal_debug import load_decoder

PINS = {
    "stories15M.gguf": "61b50d457809a5194818fd22e6724b456cd7bb9a6264c52c8110684c53f3704a",
    "stories15M.bin": "cd590644d963867a2b6e5a1107f51fad663c41d79c149fbecbbb1f95fa81f49a",
}


def verify(root):
    if any(sha(root / name) != digest for name, digest in PINS.items()):
        raise ValueError("unexpected checkpoint bytes")


def source(path):
    # Original llama2.c v0 layout. Do not derive shapes or layer order from SLIE.
    h, f, depth, heads, kv, vocab, context = np.fromfile(path, "<i4", 7).tolist()
    assert (h, f, depth, heads, kv, vocab, context) == (288, 768, 6, 6, 6, 32000, 256)
    data = np.fromfile(path, "<f4", offset=28)
    pos = 0
    weights = {}

    def take(name, shape):
        nonlocal pos
        count = int(np.prod(shape))
        weights[name + ".weight"] = (
            data[pos : pos + count].reshape(shape).astype(np.float64)
        )
        pos += count

    take("token_embd", (vocab, h))
    for part, shape in (
        ("attn_norm", (h,)),
        ("attn_q", (h, h)),
        ("attn_k", (h, h)),
        ("attn_v", (h, h)),
        ("attn_output", (h, h)),
        ("ffn_norm", (h,)),
        ("ffn_gate", (f, h)),
        ("ffn_down", (h, f)),
        ("ffn_up", (f, h)),
    ):
        for i in range(depth):
            take(f"blk.{i}.{part}", shape)
    take("output_norm", (h,))
    assert data.size - pos == context * (h // heads)
    weights["output.weight"] = weights["token_embd.weight"]
    return weights


def logits(weights, tokens):
    return reference(weights, tokens, depth=6, width=48, base=10000.0)


def run(build, root, dest):
    verify(root)
    model = root / "stories15M.gguf"
    weights = source(root / "stories15M.bin")
    net, cfg = load_decoder(model, root, build, analysis=True)
    assert net.graph.architecture == "llama" and net.context == 128
    assert cfg["attention.head_count"] == cfg["attention.head_count_kv"] == "6"
    assert set(weights) == set(net.w) and len(weights) == 57
    for key, w in weights.items():
        np.testing.assert_array_equal(np.asarray(net.w[key]), w)
    try:
        net.logits({}, [1] * 129)
    except ValueError:
        pass
    else:
        raise AssertionError("accepted input past declared GGUF context")
    try:
        load_decoder(model, root, build)
    except ValueError as e:
        assert "read-only" in str(e)
    else:
        raise AssertionError("unrestricted Llama decoder")
    prompts = [
        [1],
        [1, 5, 7, 22],
        [1, 9038, 2501, 263, 931, 29892, 9038, 2501, 263, 931],
        [(i * 883 + 7) % 32000 for i in range(128)],
    ]
    results = []
    for tokens in prompts:
        expected = logits(weights, tokens)
        actual = np.asarray(net.logits({}, tokens))
        other = np.frombuffer(
            subprocess.check_output(
                [build / "reference_logits", model, *map(str, tokens)], timeout=90
            ),
            "<f4",
        )
        errors = [float(np.max(abs(y - expected))) for y in (actual, other)]
        print(
            len(tokens),
            errors,
            actual.argmax(),
            other.argmax(),
            expected.argmax(),
            flush=True,
        )
        for row in (actual, other):
            assert row.shape == (32000,) and np.all(np.isfinite(row))
            np.testing.assert_allclose(row, expected, rtol=0, atol=2e-4)
            assert row.argmax() == expected.argmax()
        results.append(
            {
                "length": len(tokens),
                "winner": int(actual.argmax()),
                "slie_error": errors[0],
                "llama_cpp_error": errors[1],
            }
        )
    tokens = prompts[2]
    target = results[2]["winner"]
    gradients = {}
    for name in net.graph.candidates:
        grad = np.asarray(
            mx.grad(lambda x, name=name: net.logits({name: x}, tokens)[target])(
                net.w[name]
            )
        )
        idx = np.unravel_index(abs(grad).argmax(), grad.shape)

        def value(delta, name=name, idx=idx):
            changed = weights[name].copy()
            changed[idx] += delta
            return logits({**weights, name: changed}, tokens)[target]

        numerical = (value(1e-5) - value(-1e-5)) / 2e-5
        np.testing.assert_allclose(grad[idx], numerical, rtol=1e-3, atol=2e-5)
        gradients[name] = {
            "coordinate": list(map(int, idx)),
            "analytic": float(grad[idx]),
            "numerical": float(numerical),
            "absolute_error": float(abs(grad[idx] - numerical)),
        }
    assert len(gradients) == 42
    verify(root)
    with dest.open("x") as out:
        json.dump(
            {
                "sha256": PINS,
                "matched_tensors": len(weights),
                "config": cfg,
                "logits": results,
                "gradient_target": target,
                "gradients": gradients,
            },
            out,
            indent=2,
        )
    print(
        "sampled gradients",
        len(gradients),
        max(g["absolute_error"] for g in gradients.values()),
    )


if __name__ == "__main__":
    run(*map(Path, sys.argv[1:]))
