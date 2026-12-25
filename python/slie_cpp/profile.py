"""Bounded first-order sensitivity estimates for approved, unlabeled prefixes."""

import json
import zipfile
from pathlib import Path

import numpy as np

from .profile_inputs import advance, binding, initial, read_state


class SensitivityProfile:
    """Accumulate gradient energy by matrix row and column, never by prompt."""

    def __init__(self, checkpoint, shapes):
        if len(checkpoint) != 64 or len(bytes.fromhex(checkpoint)) != 32 or not shapes:
            raise ValueError("invalid profile identity")
        self.checkpoint = checkpoint
        self.shapes = {k: tuple(shape) for k, shape in shapes.items()}
        self.energy = {}
        for name, (out_dim, in_dim) in self.shapes.items():
            if not name or min(out_dim, in_dim) < 1:
                raise ValueError("invalid projection")
            self.energy[name] = np.zeros(out_dim + in_dim, dtype=np.float64)
        self.count = 0
        self._inputs = initial(checkpoint)

    @property
    def nbytes(self):
        return sum(v.nbytes for v in self.energy.values())

    def add(self, sample, *, tokens=None):
        if sample.keys() != self.energy.keys():
            raise ValueError("projection set mismatch")
        for k, v in sample.items():
            if (
                v.shape != self.energy[k].shape
                or not np.isfinite(v).all()
                or np.any(v < 0)
            ):
                raise ValueError("invalid gradient statistics")
            cut = self.shapes[k][0]
            if not np.isclose(v[:cut].sum(), v[cut:].sum(), rtol=1e-4, atol=1e-20):
                raise ValueError("inconsistent gradient energy")
        self._inputs = (
            advance(self._inputs, tokens)
            if tokens is not None and self._inputs is not None
            else None
        )
        for k, v in sample.items():
            self.energy[k] += v
        self.count += 1

    def factors(self, name):
        if not self.count:
            raise ValueError("empty profile")
        cut = self.shapes[name][0]
        mean = self.energy[name] / self.count
        return mean[:cut], mean[cut:]

    def importance(self, name, rows, columns):
        """Separable approximation of mean squared gradient at requested coordinates."""
        r, c = self.factors(name)
        return r[rows] * c[columns] / max(float(c.sum()), np.finfo(float).tiny)

    def save(self, path):
        if not self.count:
            raise ValueError("empty profile")
        meta = json.dumps(
            [1, self.checkpoint, list(self.shapes.items())], separators=(",", ":")
        ).encode()
        with Path(path).open("x+b") as stream:
            np.savez(
                stream,
                meta=np.frombuffer(meta, dtype=np.uint8),
                count=np.array(self.count, dtype=np.int64),
                energy=np.concatenate(list(self.energy.values())),
            )
            if self._inputs is not None:
                # Include the ordered digest in the pinned NPZ without adding
                # prompt arrays or requiring NumPy in the serving process.
                with zipfile.ZipFile(stream,"a") as archive:
                    archive.comment = binding(self._inputs,self.count)

    @classmethod
    def load(cls, path, checkpoint, shapes):
        obj = cls(checkpoint, shapes)
        with np.load(path, allow_pickle=False) as data:
            version, identity, items = json.loads(data["meta"].tobytes())
            if (
                version != 1
                or identity != checkpoint
                or items != [[k, list(s)] for k, s in obj.shapes.items()]
            ):
                raise ValueError("profile does not match checkpoint and projections")
            values = data["energy"]
            count = data["count"].item()
            if (
                type(count) is not int
                or count < 1
                or values.shape != (obj.nbytes // 8,)
                or values.dtype != np.float64
            ):
                raise ValueError("invalid profile payload")
            offset = 0
            sample = {}
            for k, v in obj.energy.items():
                sample[k] = values[offset : offset + v.size]
                offset += v.size
            obj.add(sample)
            obj.count = count
            obj._inputs = read_state(path,count)
        return obj


def observe(net, tokens, context):
    """Compute one sample using the frozen model's own winning token."""
    import mlx.core as mx

    from slie_cpp.internal_debug import log_odds

    if not 0 < len(tokens) <= context or any(
        type(t) is not int or not 0 <= t < net.w["token_embd.weight"].shape[0]
        for t in tokens
    ):
        raise ValueError("invalid prefix")
    winner = int(mx.argmax(net.logits({}, tokens)).item())
    gradients = mx.grad(lambda weights: log_odds(net.logits(weights, tokens), winner))(
        net.candidates
    )
    result = {}
    for key, g in gradients.items():
        square = mx.square(g.astype(mx.float32))
        result[key] = mx.concatenate([square.sum(axis=1), square.sum(axis=0)])
    mx.eval(result)
    return {k: np.asarray(v, dtype=np.float64) for k, v in result.items()}


def collect(net, checkpoint, prefixes, context):
    profile = SensitivityProfile(
        checkpoint, {k: v.shape for k, v in net.candidates.items()}
    )
    for tokens in prefixes:
        profile.add(observe(net, tokens, context), tokens=tokens)
    return profile


def main():
    """Run a streaming calibration pass separately from the training worker."""
    import argparse
    import sys

    from slie_cpp.internal_debug import digest, load_decoder

    parser = argparse.ArgumentParser(
        description="Profile approved token ID arrays, one JSON array per line on stdin"
    )
    parser.add_argument("model", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--build", type=Path, default=Path("build-context"))
    args = parser.parse_args()
    sha = digest(args.model)
    net, cfg = load_decoder(args.model, args.output.parent, args.build)

    def prefixes():
        for line in sys.stdin:
            ids = json.loads(line)
            if not isinstance(ids, list):
                raise TypeError("expected a JSON array of token IDs")
            yield ids

    profile = collect(net, sha, prefixes(), int(cfg["context_length"]))
    if digest(args.model) != sha:
        raise ValueError("checkpoint changed during profiling")
    profile.save(args.output)
    print(
        json.dumps(
            {
                "checkpoint": sha,
                "samples": profile.count,
                "matrices": len(profile.energy),
                "bytes": profile.nbytes,
            }
        )
    )


if __name__ == "__main__":
    main()
