"""Probe the first greedy split for paired public string contracts."""

import json
import tempfile
from pathlib import Path

import numpy as np
from slie_cpp.evaluation.engine import sha
from slie_cpp.session_fit import _invoke, _quote
from slie_cpp.session_learning import complete

from .coding_session import BUILD, MODEL, QWEN, WORK, engine, panel, write


def probe(out):
    prior = Path("runs/coding-session-02")
    fit = json.loads((prior / "fit.json").read_text())
    candidate = prior / "candidate.gguf"
    if (
        sha(MODEL) != QWEN
        or fit["parent"] != QWEN
        or sha(candidate) != fit["candidate"]
    ):
        raise ValueError("wrong checkpoint")
    tasks = {k: t for k, t in panel() if k.startswith(WORK[0] + "/")}
    with engine(candidate) as e:
        codes = [complete(e, t.prompt) for t in tasks.values()]
    raw = _invoke(
        [BUILD / "slie", "tokenize-batch", MODEL],
        data="".join(c.encode().hex() + "\n" for c in codes).encode(),
    )
    ids = [list(map(int, line.split())) for line in raw.splitlines()]
    rows = ['""']
    results = []
    for i in range(0, len(tasks), 2):
        pair = list(tasks.values())[i : i + 2]
        if pair[0].prompt.split("(", 1)[1] != pair[1].prompt.split("(", 1)[1]:
            raise ValueError("unpaired prompts")
        n = next(j for j, (x, y) in enumerate(zip(*ids[i : i + 2])) if x != y)
        for t in pair:
            rows.append(
                _quote(t.prompt) + " " + " ".join(map(str, [n + 1, *ids[i][:n]]))
            )
        results.append(
            {
                "outputs": codes[i : i + 2],
                "tokens": [ids[i][n], ids[i + 1][n]],
                "shared": n,
            }
        )
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp) / "weights"
        shapes = _invoke([BUILD / "slie-attention-weights", MODEL, root])
        dims = {
            k: (int(m), int(n))
            for k, n, m in (line.split() for line in shapes.decode().splitlines())
        }
        hidden, width = dims[fit["tensor"]]
        head = np.memmap(root / "output.weight.bin", dtype="<f4", mode="r").reshape(
            -1, hidden
        )
        norm = np.fromfile(root / "output_norm.weight.bin", "<f4")
        for label, path in [("original", MODEL), ("prior", candidate)]:
            data = np.frombuffer(
                _invoke(
                    [BUILD / "slie-phase-f-capture", path],
                    data=("\n".join(rows) + "\n").encode(),
                ),
                "<f4",
            ).reshape(-1, width + hidden)
            pos = 0
            for record in results:
                step = record["shared"] + 1
                pair = data[pos + step - 1 : pos + 2 * step : step]
                pos += 2 * step
                a, h = pair[:, :width], pair[:, width:]
                diff = (head[record["tokens"][0]] - head[record["tokens"][1]]) * norm
                record[label] = (
                    h @ diff / np.sqrt((h * h).mean(axis=1) + 1e-6)
                ).tolist()
                record["activation_cos"] = float(
                    a[0] @ a[1] / np.prod(np.linalg.norm(a, axis=1))
                )
            if pos != len(data):
                raise ValueError("bad capture")
    write(out / "debug.json", results)
    print(results)


if __name__ == "__main__":
    import sys

    probe(Path(sys.argv[1]))
