"""Compare MLX analysis with a direct FP64 calculation and local llama.cpp."""

import json
import subprocess
import sys
import tempfile
from pathlib import Path

import mlx.core as mx
import numpy as np
from dense_fixture import fixture
from slie_cpp.internal_debug import load_decoder


def reference(
    w, tokens, *, interleaved=True, activation=None, depth=2, width=8, base=8192.0
):
    # Independent FP64 equations including per-head causal softmax.
    def norm(x, key):
        return w[key] * x / np.sqrt(np.mean(x * x, axis=-1, keepdims=True) + 1e-5)

    def rotate(x):
        y = x.copy()
        angle = np.outer(
            np.arange(len(tokens)), base ** (-np.arange(width // 2) / (width // 2))
        )[:, None, :]
        a, b = (
            (slice(None, None, 2), slice(1, None, 2))
            if interleaved
            else (slice(width // 2), slice(width // 2, None))
        )
        y[..., a] = x[..., a] * np.cos(angle) - x[..., b] * np.sin(angle)
        y[..., b] = x[..., b] * np.cos(angle) + x[..., a] * np.sin(angle)
        return y

    h = w["token_embd.weight"][tokens]
    for i in range(depth):
        prefix = f"blk.{i}."

        def project(x, part, prefix=prefix):
            inputs = x if activation is None else activation(x)
            return inputs @ w[prefix + part + ".weight"].T

        x = norm(h, prefix + "attn_norm.weight")
        q, k, v = [
            project(x, "attn_" + name).reshape(len(tokens), -1, width) for name in "qkv"
        ]
        q, k = rotate(q), rotate(k)
        group = q.shape[1] // k.shape[1]
        attention = np.zeros_like(q)
        for pos in range(len(tokens)):
            for head in range(q.shape[1]):
                score = k[: pos + 1, head // group] @ q[pos, head] / np.sqrt(width)
                p = np.exp(score - score.max())
                attention[pos, head] = (p / p.sum()) @ v[: pos + 1, head // group]
        h = h + project(attention.reshape(len(tokens), -1), "attn_output")
        x = norm(h, prefix + "ffn_norm.weight")
        gate = project(x, "ffn_gate")
        h = h + project(gate / (1 + np.exp(-gate)) * project(x, "ffn_up"), "ffn_down")
    last = norm(h[-1], "output_norm.weight")
    if activation is not None:
        last = activation(last)
    return w.get("output.weight", w["token_embd.weight"]) @ last


def check(build, root, tied):
    path = root / "fixture.gguf"
    path.write_bytes(fixture(tied=tied))
    try:
        load_decoder(path, root, build)
    except ValueError as e:
        assert "read-only" in str(e)
    else:
        raise AssertionError("unrestricted decoder")
    net, cfg = load_decoder(path, root, build, analysis=True)
    assert cfg["architecture"] == net.graph.architecture == "llama"
    for bad in [[], [-1], [True], [32], [0] * 513]:
        try:
            net.logits({}, bad)
        except ValueError:
            continue
        raise AssertionError("invalid token sequence accepted")
    weights = {k: np.asarray(v).astype(float) for k, v in net.w.items()}
    results = []
    for tokens in [
        [1],
        [1, 5, 7, 22, 3],
        list(range(1, 29)),
        [3, 25, 1, 25, 4, 11, 3, 3, 1],
    ]:
        expected = reference(weights, tokens)
        actual = np.asarray(net.logits({}, tokens))
        raw = subprocess.check_output(
            [build / "reference_logits", path, *map(str, tokens)], timeout=60
        )
        other = np.frombuffer(raw, "<f4")
        generated = subprocess.check_output(
            [build / "slie", "generate-ids", path, "1", *map(str, tokens)], timeout=60
        )
        assert int(generated) == expected.argmax()
        errors = [float(np.max(abs(x - expected))) for x in [actual, other]]
        split = float(
            np.max(abs(reference(weights, tokens, interleaved=False) - expected))
        )
        results.append([len(tokens), *errors, split])
        print("length, MLX, llama.cpp, wrong rotary", results[-1], flush=True)
        np.testing.assert_allclose(actual, expected, rtol=0, atol=2e-5)
        assert (
            errors[1] < 2e-5 and other.argmax() == expected.argmax() == actual.argmax()
        )
        if len(tokens) > 1:
            assert split > 0.01
    gradient_errors = []
    for name in net.graph.candidates:
        grad = np.asarray(
            mx.grad(lambda v, name=name: net.logits({name: v}, tokens)[5])(net.w[name])
        )
        idx = np.unravel_index(abs(grad).argmax(), grad.shape)

        def value(delta, name=name, idx=idx):
            changed = weights[name].copy()
            changed[idx] += delta
            return reference({**weights, name: changed}, tokens)[5]

        numerical = (value(1e-5) - value(-1e-5)) / 2e-5
        np.testing.assert_allclose(grad[idx], numerical, rtol=2e-4, atol=1e-5)
        gradient_errors.append(float(abs(grad[idx] - numerical)))
    return {
        "tied": tied,
        "comparisons": results,
        "gradients": len(gradient_errors),
        "max_gradient_error": max(gradient_errors),
    }


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as tmp:
        results = [check(Path(sys.argv[1]), Path(tmp), tied) for tied in (False, True)]
        Path(sys.argv[2]).write_text(json.dumps(results, indent=2))
