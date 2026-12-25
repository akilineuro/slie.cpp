"""Independent token-ID CPU and optional Metal inference checks on pinned local Stories15M."""

import argparse
import json
import os
import subprocess
import tempfile
from math import prod
from pathlib import Path
from struct import pack

import numpy as np
from dense_fixture import fixture
from pretrained_parity import logits, source, verify
from slie_cpp import Engine


def reject(*args):
    result = subprocess.run(args, check=False, capture_output=True, timeout=30)
    assert result.returncode > 0 and result.stderr and not result.stdout, result


def run(build, root, tmp, metal=False):
    verify(root)
    model = root / "stories15M.gguf"
    cli = build / "slie"
    weights = source(root / "stories15M.bin")
    output = tmp / "rows.bin"
    runner = "check_metal_tokens" if metal else "check_token_model"
    backend_args = ["--metal"] if metal else []
    subprocess.run([build / runner, model, output], check=True, timeout=120)
    rows = np.fromfile(output, "<f4").reshape(13 if metal else 12, 32000)
    report = []

    def compare(tokens):
        row = rows[len(report)]
        expected = logits(weights, tokens)
        other = np.frombuffer(
            subprocess.check_output(
                [build / "reference_logits", model, *map(str, tokens)], timeout=90
            ),
            "<f4",
        )
        assert expected.shape == row.shape == other.shape
        for actual in (row, other):
            assert np.isfinite(actual).all()
            np.testing.assert_allclose(actual, expected, rtol=0, atol=2e-4)
            assert actual.argmax() == expected.argmax()
        np.testing.assert_allclose(row, other, rtol=0, atol=2e-4)
        winner = int(expected.argmax())
        report.append(
            {
                "tokens": len(tokens),
                "winner": winner,
                "fp64_error": float(np.max(abs(row - expected))),
                "llama_cpp_error": float(np.max(abs(row - other))),
            }
        )
        return winner

    compare([1])
    prompt = [1, 9038, 2501, 263, 931, 29892, 9038, 2501, 263, 931]
    predicted = []
    for _ in range(5):
        predicted.append(compare(prompt + predicted))
    ids = subprocess.check_output(
        [cli, "generate-ids", model, *backend_args, "5", *map(str, prompt)], text=True
    )
    assert list(map(int, ids.split())) == predicted
    full = [(i * 883 + 7) % 32000 for i in range(128)]
    if metal:
        compare(full)
        a, b = full[:66], full[:65] + [31999]
        for tokens in (a, b, b, b + [11], a + [15], [1] + a[1:] + [15]):
            compare(tokens)
        for key, value in (
            ("COMPUTE", "fp16"),
            ("FLASH", "1"),
            ("TENSOR", "1"),
            ("MATMUL", "1"),
        ):
            result = subprocess.run(
                [cli, "generate-ids", model, "--metal", "1", "1"],
                env={**os.environ, "SLIE_METAL_" + key: value},
                check=False,
                capture_output=True,
                timeout=30,
            )
            assert result.returncode > 0 and b"requires FP32" in result.stderr
        # Valid dense CPU layouts can still be unsupported on device.
        wide = fixture(
            width=160,
            metadata={
                "llama.attention.head_count": pack("<II", 4, 2),
                "llama.attention.head_count_kv": pack("<II", 4, 1),
                "llama.rope.dimension_count": pack("<II", 4, 80),
            },
        )

        def half_weights(name, dims):
            return (
                (1, bytes(2 * prod(dims)))
                if len(dims) == 2
                else (0, pack("<f", 1.0) * prod(dims))
            )

        for data, reason in (
            (wide, b"head width"),
            (fixture(encode=half_weights), b"F32 weights"),
        ):
            unsupported = tmp / "unsupported.gguf"
            unsupported.write_bytes(data)
            subprocess.check_output(
                [cli, "generate-ids", unsupported, "1", "1"], timeout=30
            )
            result = subprocess.run(
                [cli, "generate-ids", unsupported, "--metal", "1", "1"],
                check=False,
                capture_output=True,
                timeout=30,
            )
            assert (
                result.returncode > 0 and reason in result.stderr and not result.stdout
            )
        for tied in (False, True):
            tiny = tmp / "grouped.gguf"
            tiny.write_bytes(fixture(tied=tied))
            tokens = [1, 5, 7, 9]
            predicted_ids = subprocess.check_output(
                [cli, "generate-ids", tiny, "--metal", "3", *map(str, tokens)],
                text=True,
            )
            for token in map(int, predicted_ids.split()):
                expected = np.frombuffer(
                    subprocess.check_output(
                        [build / "reference_logits", tiny, *map(str, tokens)]
                    ),
                    "<f4",
                )
                assert token == expected.argmax()
                tokens.append(token)
            assert len(tokens) == 7
    else:
        compare([1, 9038, 2501])
        compare([1, 5, 7, 22])
        compare(full)
        compare(full[:33])
        for _ in range(2):
            compare(full[:32] + [31999])
    assert len(report) == len(rows)
    for count, token in ((0, 1), (129, 1), (1, 32000), (1, 2**32)):
        reject(cli, "generate-ids", model, *backend_args, str(count), str(token))
    if "tokenize-batch" in subprocess.check_output([cli, "--help"], text=True):
        assert subprocess.check_output([cli, "tokenize", model, "hello"]).split() == [b"22172"]
    else:
        reject(cli, "tokenize", model, "hello")
    reject(build / "slie-attention-weights", model, tmp / "export")
    if "tokenize-batch" in subprocess.check_output([cli, "--help"], text=True):
        with Engine(model, backend="metal" if metal else "cpu") as engine:
            text = "Once upon a time, Once upon a time"
            assert engine.frozen_only and engine.prompt_matches(text, prompt)
            engine.submit(text, 5)
            events = [event for _ in range(5) for event in engine.tick()]
            assert [event.token for event in events] == predicted
            assert all(event.prompt_tokens == len(prompt) for event in events)
            assert events[-1].finish
    for i, kwargs in enumerate(
        (
            {"metadata": {"llama.rope.dimension_count": pack("<II", 4, 4)}},
            {"drop": "blk.1.attn_k.weight"},
            {"metadata": {"llama.attention.head_count_kv": pack("<II", 4, 3)}},
        )
    ):
        bad = tmp / f"bad{i}.gguf"
        bad.write_bytes(fixture(**kwargs))
        reject(cli, "generate-ids", bad, *backend_args, "1", "1")
    verify(root)
    return {"greedy": predicted, "rows": report}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("build", type=Path)
    parser.add_argument("root", type=Path)
    parser.add_argument("--metal", action="store_true")
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as tmp:
        print(json.dumps(run(args.build, args.root, Path(tmp), args.metal), indent=2))
