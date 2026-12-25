"""Run on any C++20 build. No tokenizer or GPU required."""

import subprocess
import sys
import tempfile
from math import prod
from pathlib import Path
from struct import pack

from dense_fixture import fixture
from gguf_fixture import string


def check(cli, bridge):
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        model = root / "tiny.gguf"

        def call(*args):
            return subprocess.run(
                args, check=False, capture_output=True, text=True, timeout=20
            )

        for tied in (False, True):
            original = fixture(tied=tied)
            model.write_bytes(original)
            generated = call(cli, "generate-ids", model, "3", "1", "5", "7")
            assert generated.returncode == 0, generated.stderr
            ids = generated.stdout.split()
            assert len(ids) == 3 and all(0 <= int(i) < 32 for i in ids)
            replay = call(cli, "generate-ids", model, "1", "1", "5", "7", *ids[:2])
            assert replay.returncode == 0 and replay.stdout.split() == ids[2:]
            folder = root / str(tied)
            result = call(bridge, model, folder, "--analysis")
            assert result.returncode == 0, result.stderr
            fields = dict(
                row.split() for row in (folder / "config").read_text().splitlines()
            )
            assert fields["architecture"] == "llama" and fields["block_count"] == "2"
            assert len(result.stdout.splitlines()) == 21 - int(tied)
            assert (folder / "output.weight.bin").exists() != tied
            assert not list(folder.glob("*.bias.bin"))
            assert call(cli, "validate", model).returncode != 0
            assert call(bridge, model, root / "default").returncode != 0
            assert (
                call(bridge, model, folder, root / "edit.gguf", "--internal").returncode
                != 0
            )
            assert not (root / "edit.gguf").exists() and model.read_bytes() == original
        # Implicit full KV width and absent padding in legacy Llama GGUFs.
        full = {
            f"blk.{i}.attn_{part}.weight": (32, 32) for i in range(2) for part in "kv"
        }
        missing = pack("<II", 4, 0xFFFFFFFF)
        model.write_bytes(
            fixture(
                omit_kv=True,
                extra=full,
                metadata={"tokenizer.ggml.padding_token_id": missing},
            )
        )
        folder = root / "implicit"
        result = call(bridge, model, folder, "--analysis")
        assert result.returncode == 0, result.stderr
        fields = dict(
            row.split() for row in (folder / "config").read_text().splitlines()
        )
        assert (
            fields["attention.head_count_kv"] == fields["attention.head_count"] == "4"
        )
        assert call(cli, "validate", model).returncode != 0

        # Portable known-value blocks. No external quantizer or ML runtime.
        checks = {}

        def mixed(name, dims):
            n = prod(dims)
            if len(dims) == 1:
                return 0, pack("<f", 1.0) * n
            kind = (6, 8, 12, 14)[len(checks) % 4]
            width, block, value = {
                6: (32, pack("<e", 0.25) + bytes(4) + bytes([0x33]) * 16, -3.25),
                8: (32, pack("<e", 0.125) + bytes([0xFD]) * 32, -0.375),
                12: (
                    256,
                    pack("<ee", 0.25, 0.125)
                    + bytes([1]) * 8
                    + bytes([0x11]) * 4
                    + bytes([0x33]) * 128,
                    0.625,
                ),
                14: (
                    256,
                    bytes([0x33]) * 128
                    + bytes(64)
                    + bytes([1]) * 16
                    + pack("<e", 0.125),
                    -3.625,
                ),
            }[kind]
            checks[name] = (n, value)
            return kind, block * (n // width)

        model.write_bytes(fixture(width=256, encode=mixed))
        mixed_dir = root / "mixed"
        result = call(bridge, model, mixed_dir, "--analysis")
        assert result.returncode == 0, result.stderr
        for name, (n, value) in checks.items():
            assert (mixed_dir / (name + ".bin")).read_bytes() == pack(
                "<f", value
            ) * n, name
        assert call(cli, "validate", model).returncode != 0
        assert (
            call(
                bridge, model, mixed_dir, root / "changed.gguf", "--internal"
            ).returncode
            != 0
        )
        assert not (root / "changed.gguf").exists()

        for issue, message in (
            ("unsupported", "decoding unsupported for Q4_1"),
            ("block", "invalid block width"),
            ("nonfinite", "non-finite decoded tensor"),
            ("truncated", "tensor"),
        ):

            def encode(name, dims, issue=issue):
                n = prod(dims)
                if name == "blk.1.ffn_down.weight":
                    if issue == "unsupported":
                        return 3, bytes(n // 32 * 20)
                    if issue == "block":
                        return 12, bytes(n // 256 * 144)
                    if issue == "nonfinite":
                        return 8, bytes(34 * (n // 32 - 1)) + pack(
                            "<e", float("inf")
                        ) + bytes([1] * 32)
                    return 8, bytes(n // 32 * 34 - 1)
                return 0, bytes(4 * n)

            model.write_bytes(fixture(encode=encode))
            output = root / "partial"
            result = call(bridge, model, output, "--analysis")
            assert result.returncode != 0 and message in result.stderr, result
            assert not result.stdout and not output.exists()
        existing = root / "existing"
        existing.mkdir()
        (existing / "config").write_text("preserve")
        model.write_bytes(fixture())
        assert call(bridge, model, existing, "--analysis").returncode != 0
        assert (existing / "config").read_text() == "preserve"

        for data in [
            fixture(omit_kv=True),
            fixture(metadata={"tokenizer.ggml.padding_token_id": pack("<II", 4, 32)}),
            fixture(metadata={"tokenizer.ggml.bos_token_id": missing}),
            fixture(metadata={"tokenizer.ggml.eos_token_id": missing}),
            fixture(metadata={"llama.attention.head_count_kv": pack("<II", 4, 0)}),
            fixture(metadata={"llama.attention.head_count_kv": pack("<If", 6, 2.0)}),
            fixture(extra={"blk.0.attn_q.bias": (32,)}),
            fixture(extra={"blk.0.attn_k.weight": (32, 32)}),
            fixture(extra={"output.bias": (32,)}),
            fixture(drop="blk.1.ffn_down.weight"),
            fixture(metadata={"general.architecture": pack("<I", 8) + string("other")}),
            fixture(metadata={"llama.rope.dimension_count": pack("<II", 4, 4)}),
            fixture(metadata={"llama.attention.head_count_kv": pack("<II", 4, 3)}),
            fixture(metadata={"llama.vocab_size": pack("<II", 4, 31)}),
            fixture(metadata={"llama.expert_count": pack("<II", 4, 4)}),
            fixture(
                metadata={"llama.rope.scaling.type": pack("<I", 8) + string("linear")}
            ),
            fixture(metadata={"llama.attention.sliding_window": pack("<II", 4, 64)}),
        ]:
            model.write_bytes(data)
            rejected = call(cli, "generate-ids", model, "1", "1")
            assert rejected.returncode > 0 and not rejected.stdout
            result = call(bridge, model, root / "rejected", "--analysis")
            assert result.returncode != 0 and not (root / "rejected").exists(), result


if __name__ == "__main__":
    check(*sys.argv[1:])
