"""Public, expiring acquisition probes. No user records or assessment labels."""

import hashlib
import math
import subprocess
import time
from bisect import bisect_left
from dataclasses import dataclass, field
from itertools import pairwise

from .evaluation.checkpoint import canonical
from .secret_exclusion import excluded


@dataclass(frozen=True)
class AcquisitionBank:
    """Four approved (direct, paraphrase, answer) triples in two disjoint pairs."""

    scope: str
    parent: str
    generation: int
    examples: tuple[tuple[str, str, str], ...] = field(repr=False)
    expires: float
    consent: bool = False

    def authorize(self, scope, parent, generation):
        if (
            self.consent is not True
            or type(self.generation) is not int
            or (scope, parent, generation) != (self.scope, self.parent, self.generation)
            or type(self.expires) not in (int, float)
            or not math.isfinite(self.expires)
            or self.expires <= time.time()
        ):
            raise PermissionError("unauthorized acquisition probes")

    def encode(self, model, build, header):
        if type(self.examples) is not tuple or len(self.examples) != 4 or not header:
            raise ValueError("expected two public contrast pairs and a header")
        texts = []
        for item in self.examples:
            if (
                type(item) is not tuple
                or len(item) != 3
                or any(
                    type(t) is not str or not t.strip() or len(t) > 4096 for t in item
                )
            ):
                raise ValueError("invalid acquisition example")
            for prompt in item[:2]:
                for h in ("", header):
                    x = h + prompt
                    if excluded(x, item[2].encode()):
                        raise PermissionError("excluded acquisition input")
                    texts.extend((x, x + item[2]))
        lines = subprocess.check_output(
            [build / "slie", "tokenize-batch", model],
            input="".join(t.encode().hex() + "\n" for t in texts),
            text=True,
        ).splitlines()
        tokens = [tuple(map(int, line.split())) for line in lines]
        if len(tokens) != len(texts):
            raise ValueError("missing probe tokenization")
        samples = []
        for x, y in zip(tokens[::2], tokens[1::2], strict=True):
            if not x or len(x) > 4095 or min(y, default=-1) < 0 or y[:-1] != x:
                raise ValueError("expected a stable single token answer")
            samples.append((x, y[-1]))
        panels = []
        for pair in (samples[:8], samples[8:]):
            answers = tuple(pair[i][1] for i in (0, 4))
            prompts = tuple(pair[i][0] for i in (0, 4, 1, 5, 2, 6, 3, 7))
            if (
                len(set(answers)) != 2
                or any(t != answers[i // 4] for i, (_, t) in enumerate(pair))
                or any(set(answers).intersection(x) for x in prompts)
            ):
                raise ValueError("invalid or exposed acquisition contrast")
            panels.append({"prompts": prompts, "answers": answers})
        separate(panels, ())
        return panels


def separate(panels, reserved):
    roots = tuple(x for panel in panels for x in panel["prompts"])
    if len(roots) != 16:
        raise PermissionError("incomplete acquisition prompts")
    separate_roots(roots, reserved)


def separate_roots(roots, reserved):
    """Reject equal or nested planning inputs, including hidden reserved ancestors."""
    selected = sorted(roots)
    if not selected or any(b[: len(a)] == a for a, b in pairwise(selected)):
        raise PermissionError("overlapping acquisition prompts")
    # A reserved root may have several descendants. Its immediate successor
    # in the combined ordering may itself be reserved, hiding a later match.
    for row in reserved:
        root = tuple(row)
        i = bisect_left(selected, root)
        if (i < len(selected) and selected[i][: len(root)] == root) or (
            i and root[: len(selected[i - 1])] == selected[i - 1]
        ):
            raise PermissionError("nested acquisition prompts")


def identity(panels):
    return hashlib.sha256(canonical(["acquisition-v1", panels])).hexdigest()
