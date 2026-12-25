"""Greedy inference on reloaded GGUFs. Grading happens after generation."""

import json
import sys
from pathlib import Path

from slie_cpp import Engine
from slie_cpp.evaluation.engine import sha

from experiments.profile_trial import MODEL


def read(path):
    return json.loads(path.read_text())


def grade(tokens, raw, target, answer):
    line = raw.partition(b"\n")[0].decode(errors="replace").strip()
    return {
        "tokens": tokens,
        "bytes": raw.hex(),
        "first": tokens[0] == target,
        "line": line == answer.strip(),
    }


def execute(engine, items, limit, cached):
    pending = {}
    output = {}
    for key, text, length in items:
        ident = engine.submit(text, limit)
        pending[ident] = (key, length, [], bytearray())
    for _ in range((limit + 1) * len(items)):
        if not pending:
            break
        for e in engine.tick():
            key, length, tokens, raw = pending[e.id]
            if (
                e.cached_tokens != cached
                or e.prompt_tokens != length
                or e.generated != len(tokens) + 1
            ):
                raise ValueError(("unexpected generation", key, e, cached, length))
            tokens.append(e.token)
            raw.extend(e.piece)
            if e.finish:
                output[key] = (tokens, bytes(raw))
                del pending[e.id]
    if pending or len(output) != len(items):
        raise ValueError("missing outputs")
    return output


def evaluate(model, data, mode):
    cache = mode == "cached"
    header = data["header"] if mode != "plain" else ""
    encoded = data["encoded"]["header" if header else "plain"]
    items = [
        ((k, i), header + p, len(encoded[k][i]["x"]))
        for k, rows in data["cases"].items()
        for i, (p, _) in enumerate(rows)
    ]
    outputs = {}
    cached = data["header_tokens"] // 64 * 64 if cache else 0
    with Engine(
        model, q8=True, slots=4096, concurrency=8, public_prefix=header if cache else ""
    ) as engine:
        for offset in range(0, len(items), 8):
            outputs.update(
                execute(engine, items[offset : offset + 8], data["decode"], cached)
            )
            print(mode, len(outputs), flush=True)
    return {
        k: [
            grade(*outputs[k, i], encoded[k][i]["target"], y)
            for i, (_, y) in enumerate(rows)
        ]
        for k, rows in data["cases"].items()
    }


def run(root, pin, label):
    if label not in ("base", "A", "ordinary", "protected", "native-A"):
        raise ValueError("unknown checkpoint")
    protocol = root / "protocol.json"
    if sha(protocol) != pin:
        raise ValueError("wrong protocol")
    data = read(protocol)
    path = MODEL if label == "base" else root / label / "candidate.gguf"
    expected = (
        data["model"]
        if label == "base"
        else (path.parent / "candidate.sha256").read_text().strip()
    )
    if sha(path) != expected:
        raise ValueError("changed checkpoint")
    if label != "base":
        parent = (
            data["model"]
            if label in ("A", "native-A")
            else (root / "A" / "candidate.sha256").read_text().strip()
        )
        if read(path.parent / "training.json")["model"] != parent:
            raise ValueError("wrong lineage")
    for mode in data["modes"]:
        dest = root / f"{label}.{mode}.json"
        if dest.exists():
            raise ValueError("already evaluated")
        records = evaluate(path, data, mode)
        if sha(path) != expected or sha(protocol) != pin:
            raise ValueError("changed inputs")
        with dest.open("x") as f:
            json.dump(
                {"model": expected, "protocol": pin, "mode": mode, "records": records},
                f,
                indent=2,
            )
        if (
            mode == "cached"
            and records != read(root / f"{label}.header.json")["records"]
        ):
            raise ValueError("cache changed inference")


if __name__ == "__main__":
    run(Path(sys.argv[1]), *sys.argv[2:])
