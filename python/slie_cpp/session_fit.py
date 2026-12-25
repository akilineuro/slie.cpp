"""Local Metal worker. Fit one standalone candidate from a bounded verified batch."""

import subprocess
import tempfile
from pathlib import Path

from .evaluation.engine import sha
from .secret_exclusion import excluded


def _invoke(args, *, data=None):
    return subprocess.check_output(args, input=data, timeout=120)


def _quote(text):
    return '"' + text.replace("\\", "\\\\").replace('"', '\\"') + '"'


def fit_checkpoint(
    model, build, destination, parent, scope, records, *, shared_moves=False
):
    import mlx.core as mx
    import numpy as np

    from .constrained_repair import protected_update

    model, build, destination = map(Path, (model, build, destination))
    if not scope or sha(model) != parent or destination.exists():
        raise ValueError("parent or destination mismatch")
    if (
        not 2 <= len(records) <= 64
        or len({r.prompt for r in records}) != len(records)
        or not any(r.repair for r in records)
        or all(r.repair for r in records)
        or any(
            excluded(r.prompt, r.answer.encode())
            or len(r.prompt.encode()) > 1024
            or len(r.answer.encode()) > 512
            for r in records
        )
    ):
        raise ValueError("ineligible batch")
    # The learned continuation is the successful expression, without retry feedback.
    continuations = [r.answer.rstrip() + "\n\n" for r in records]
    encoded = "".join(s.encode().hex() + "\n" for s in continuations)
    ids = [
        list(map(int, line.split()))
        for line in _invoke(
            [build / "slie", "tokenize-batch", model], data=encoded.encode()
        ).splitlines()
    ]
    if (
        len(ids) != len(records)
        or any(not 1 <= len(y) <= 32 for y in ids)
        or sum(map(len, ids)) > 256
    ):
        raise ValueError("decision capacity exceeded")
    lines = ['""'] + [
        _quote(r.prompt) + " " + " ".join(map(str, [len(y), *y[:-1]]))
        for r, y in zip(records, ids, strict=True)
    ]
    tool = build / "slie-attention-weights"
    with tempfile.TemporaryDirectory(dir=destination.parent) as tmp:
        root = Path(tmp)
        weights = root / "weights"
        shapes = _invoke([tool, model, weights]).decode()
        dims = {
            k: (int(m), int(n))
            for k, n, m in (line.split() for line in shapes.splitlines())
        }
        key = max(
            (k for k in dims if k.endswith(".ffn_down.weight")),
            key=lambda k: int(k.split(".")[1]),
        )
        hidden, width = dims[key]

        def weight(k):
            return np.fromfile(weights / (k + ".bin"), "<f4").reshape(dims[k])

        raw = _invoke(
            [build / "slie-phase-f-capture", model],
            data=("\n".join(lines) + "\n").encode(),
        )
        y = mx.array([i for row in ids for i in row])
        mask = np.array(
            [r.repair for r, seq in zip(records, ids, strict=True) for _ in seq]
        )
        data = np.frombuffer(raw, "<f4").reshape(y.size, width + hidden)
        a, h = data[:, :width], data[:, width:]
        head = mx.array(weight("output.weight")) * mx.array(
            weight("output_norm.weight").ravel()
        )

        def score(x):
            rms = mx.sqrt(mx.mean(x * x, axis=1, keepdims=True) + 1e-6)
            logits = (x / rms) @ head.T
            index = mx.arange(y.size)
            correct = logits[index, y]
            logits[index, y] = -mx.inf
            rival = mx.argmax(logits, axis=1)
            return correct - logits[index, rival], rival, rms

        if shared_moves:
            # Tie normalized residual shifts for identical verified continuations.
            # Each iteration uses the least confident member at each token.
            groups = {}
            offset = 0
            for r, seq in zip(records, ids, strict=True):
                if r.repair:
                    groups.setdefault(tuple(seq), []).append(offset)
                offset += len(seq)
            pairs = [
                np.array(offsets)[:, None] + np.arange(len(seq))
                for seq, offsets in groups.items()
                if len(offsets) > 1
            ]
            if not pairs:
                raise ValueError("no equivalent repairs")
        x = mx.array(h)
        gap, rival, rms = score(x)
        if np.any(np.array(gap)[~mask] < -0.01):
            raise ValueError("inconsistent protection trace")
        for _ in range(32):
            if np.min(np.array(gap)[mask]) >= 1.0:
                break
            direction = head[y] - head[rival]
            gain = mx.where(mx.array(mask), mx.maximum(0, 1.5 - gap), 0)
            if shared_moves:
                source = np.arange(y.size, dtype=np.int32)
                margins = np.array(gap)
                for indices in pairs:
                    weakest = indices[
                        margins[indices].argmin(axis=0), np.arange(indices.shape[1])
                    ]
                    source[indices] = weakest
                direction = direction[mx.array(source)]
                gain = gain[mx.array(source)]
            x = x + direction * gain[:, None] * rms / mx.sum(
                direction**2, axis=1, keepdims=True
            )
            gap, rival, rms = score(x)
        if np.min(np.array(gap)[mask]) < 1.0:
            raise ValueError("infeasible target")
        # All protected positions are equality constraints for small sessions.
        delta = protected_update(
            a[~mask], a, np.array(x) - h, np.array(gap)[~mask], feature_noise=0.1
        )
        edits = root / "edits"
        edits.mkdir()
        delta.tofile(edits / (key + ".bin"))
        digest = (
            _invoke([tool, model, edits, destination, "--internal"]).decode().strip()
        )
        if sha(destination) != digest or sha(model) != parent:
            raise ValueError("checkpoint drift")
        return {
            "parent": parent,
            "candidate": digest,
            "scope": scope,
            "tensor": key,
            "repairs": sum(r.repair for r in records),
            "protected": sum(not r.repair for r in records),
            "decisions": int(y.size),
            "rank_bound": int(np.any(np.array(x) != h, axis=1).sum()),
        }
