"""Trace verified programs through the final Metal projection, without fitting."""

import ast
import json
import tempfile
from pathlib import Path

import numpy as np
from slie_cpp.evaluation.engine import sha
from slie_cpp.principles import rename, verified
from slie_cpp.rule_transfer import Substitute, contract
from slie_cpp.session_fit import _invoke, _quote
from slie_cpp.session_learning import complete
from slie_cpp.string_compat import request

from .coding_session import (
    BUILD,
    MODEL,
    QWEN,
    SCOPE,
    WORK,
    engine,
    unary_methods,
    write,
)

PRIOR = Path("runs/coding-session-03")


def paths(e):
    task = request(WORK[0], SCOPE)
    base = complete(e, task.prompt)
    if not verified(task, base):
        raise ValueError("missing verified repair")
    rule = ast.parse(base.strip(), mode="eval").body
    param = ast.parse(task.prompt + " None").body[0].args.args[1].arg
    for alias in [WORK[0], "fn"]:
        for neutral in [False, True]:
            t = contract(WORK[0], SCOPE, "text", alias, neutral=neutral)
            tree = rename(rule, [param], ["arg"]) if neutral else rule
            yield alias + ":" + str(neutral), t, " " + ast.unparse(tree)
    for op in unary_methods():
        unary = request(op, SCOPE)
        code = complete(e, unary.prompt)
        if not verified(unary, code):
            continue
        for rev in [False, True]:
            t = contract(WORK[0], SCOPE, "text", "fn", op, reverse=rev)
            inner, outer = (code, base) if rev else (base, code)
            tree = Substitute(ast.parse(inner.strip(), mode="eval").body).visit(
                ast.parse(outer.strip(), mode="eval").body
            )
            yield op + ":" + str(rev), t, " " + ast.unparse(tree)


def probe(out):
    import mlx.core as mx

    fit = json.loads((PRIOR / "fit.json").read_text())
    model = PRIOR / "candidate.gguf"
    if sha(MODEL) != QWEN or fit["parent"] != QWEN or sha(model) != fit["candidate"]:
        raise ValueError("wrong checkpoint")
    results = {}
    prompts = []
    with engine(model) as e:
        for label, t, code in paths(e):
            if not verified(t, code):
                raise ValueError("failed reference")
            output = complete(e, t.prompt)
            results[label] = {
                "target": code,
                "output": output,
                "passed": verified(t, output),
            }
            prompts.append(t.prompt)
    raw = _invoke(
        [BUILD / "slie", "tokenize-batch", MODEL],
        data="".join(
            r["target"].encode().hex() + "\n" for r in results.values()
        ).encode(),
    )
    ids = [list(map(int, line.split())) for line in raw.splitlines()]
    rows = ['""'] + [
        _quote(p) + " " + " ".join(map(str, [len(y), *y[:-1]]))
        for p, y in zip(prompts, ids, strict=True)
    ]
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp) / "weights"
        shapes = _invoke([BUILD / "slie-attention-weights", MODEL, root])
        dims = {
            k: (int(m), int(n))
            for k, n, m in (line.split() for line in shapes.decode().splitlines())
        }
        hidden, width = dims[fit["tensor"]]
        head = mx.array(
            np.fromfile(root / "output.weight.bin", "<f4").reshape(-1, hidden)
        ) * mx.array(np.fromfile(root / "output_norm.weight.bin", "<f4"))
        for label, path in [("parent", MODEL), ("prior", model)]:
            data = np.frombuffer(
                _invoke(
                    [BUILD / "slie-phase-f-capture", path],
                    data=("\n".join(rows) + "\n").encode(),
                ),
                "<f4",
            ).reshape(-1, width + hidden)
            h = mx.array(data[:, width:])
            logits = (
                h / mx.sqrt(mx.mean(h * h, axis=1, keepdims=True) + 1e-6)
            ) @ head.T
            y = mx.array([v for row in ids for v in row])
            i = mx.arange(y.size)
            correct = logits[i, y]
            logits[i, y] = -mx.inf
            gaps = np.array(correct - mx.max(logits, axis=1))
            offset = 0
            for r, row in zip(results.values(), ids, strict=True):
                g = gaps[offset : offset + len(row)]
                offset += len(row)
                r[label] = g.tolist()
                if label == "prior":
                    n = next((i for i, x in enumerate(g) if x < 0), None)
                    r["first_loss"] = n
                    print(
                        r["output"],
                        n,
                        round(float(g[n]), 2) if n is not None else None,
                        flush=True,
                    )
    write(out / "debug.json", results)


if __name__ == "__main__":
    import sys

    probe(Path(sys.argv[1]))
