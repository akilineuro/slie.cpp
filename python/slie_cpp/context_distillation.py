"""Offline source-conditioned teacher. Never register passages with inference."""

import hashlib
import math
import time
from dataclasses import dataclass, field

from .evaluation.checkpoint import canonical
from .evaluation.engine import sha
from .evaluation.reliability import canonical as normalize
from .guard_audit import scores
from .sequence_targets import pieces


@dataclass(frozen=True)
class Target:
    index: int
    context: str
    prompt: tuple[int, ...] = field(repr=False)
    answer: tuple[int, ...] = field(repr=False)
    probabilities: tuple[float, ...] = field(repr=False)


def identity(text):
    return hashlib.sha256(text.encode()).hexdigest()


def encode(data, tokenize):
    """Reserve every scored decision, including continuations of withheld prompts."""
    texts = []
    cases = []
    sources = data["sources"]
    if not normalize(data["header"]) or any(
        normalize(s) in normalize(data["header"]) for s in sources.values()
    ):
        raise ValueError("invalid public header")
    seen = set()
    for split, rows in data["splits"].items():
        for i, row in enumerate(rows):
            prompt, answer = row["prompt"], row["answer"]
            name = normalize(prompt)
            if (
                not name
                or name in seen
                or any(
                    normalize(p) in name or name in normalize(p)
                    for p in sources.values()
                )
            ):
                raise ValueError("overlapping prompt or source")
            if (
                not answer.endswith("\n")
                or not answer[:-1].strip()
                or "\n" in answer[:-1]
            ):
                raise ValueError("expected one complete line")
            seen.add(name)
            for context, header in (("plain", ""), ("header", data["header"])):
                for teacher in (False, True) if split == "train" else (False,):
                    prefix = (
                        header + (sources[row["skill"]] if teacher else "") + prompt
                    )
                    texts.extend([prefix, prefix + answer])
                    cases.append((split, i, context, teacher))
    encoded = tokenize(texts)
    decisions = set()
    inputs = {}
    for (split, i, context, teacher), x, full in zip(
        cases, encoded[::2], encoded[1::2], strict=True
    ):
        if (
            not x
            or full[: len(x)] != x
            or not len(x) < len(full) <= 32768
            or any(type(t) is not int or not 0 <= t < 2**32 for t in full)
        ):
            raise ValueError("invalid token boundary")
        digest = hashlib.sha256()
        for pos, token in enumerate(full):
            digest.update(token.to_bytes(4, "little"))
            if pos + 1 < len(x) or pos + 1 == len(full):
                continue
            prefix = digest.digest()
            if prefix in decisions:
                raise ValueError("overlapping token decisions")
            decisions.add(prefix)
        if split == "train":
            inputs[i, context, teacher] = (x, full[len(x) :])
    return inputs


def _assess(inputs, records):
    """Require unanimous support across schedules and both public contexts."""
    diagnostics = []
    targets = []
    for i in sorted({k[0] for k in inputs}):
        pending = []
        report = {"index": i, "contexts": {}}
        for mode in ("plain", "header"):
            x, y = inputs[i, mode, False]
            if y != inputs[i, mode, True][1]:
                raise ValueError("source changed answer tokenization")
            outcomes = []
            probabilities = []
            for serial in (False, True):
                pair = []
                for teacher in (False, True):
                    seq = records[serial][i, mode, teacher]
                    if (
                        not seq
                        or [t for t, _, _ in seq] != y
                        or any(
                            type(p) is not int
                            or p < 0
                            or not math.isfinite(nll)
                            or nll < 0
                            for _, p, nll in seq
                        )
                    ):
                        raise ValueError("unbound score")
                    pair.append(
                        (
                            all(t == p for t, p, _ in seq),
                            math.fsum(nll for _, _, nll in seq),
                        )
                    )
                    if teacher:
                        probabilities.append(tuple(math.exp(-nll) for _, _, nll in seq))
                base, source = pair
                outcomes.append(
                    {
                        "base": base[0],
                        "source": source[0],
                        "nll_gain": base[1] - source[1],
                    }
                )
            report["contexts"][mode] = outcomes
            if all(
                r["source"] and not r["base"] and r["nll_gain"] > 0 for r in outcomes
            ):
                conservative = tuple(
                    min(a, b) for a, b in zip(*probabilities, strict=True)
                )
                pending.append(Target(i, mode, tuple(x), tuple(y), conservative))
        report["eligible"] = len(pending) == 2
        if report["eligible"]:
            targets.extend(pending)
        diagnostics.append(report)
    return diagnostics, tuple(targets)


def compare(data, model, build, *, scope, approved, tokenize, verify, authorize, admit):
    """Host owns the approved digest, clock-limited grant, tokenizer and independent verifier."""

    def check():
        if (
            not scope
            or scope != data["scope"]
            or hashlib.sha256(canonical(data)).hexdigest() != approved
            or type(data["expires"]) not in (int, float)
            or not time.time() < data["expires"] < math.inf
            or authorize(scope, approved) is not True
        ):
            raise PermissionError("invalid or expired offline grant")

    check()
    if sha(model) != data["model"]:
        raise PermissionError("wrong parent")
    for skill, passage in data["sources"].items():
        if not normalize(passage) or identity(passage) != data["source_ids"][skill]:
            raise PermissionError("unbound source")
    for row in data["splits"]["train"]:
        if verify(row, data["sources"][row["skill"]]) is not True:
            raise PermissionError("unverified training label")
    check()
    inputs = encode(data, tokenize)
    if not inputs:
        raise ValueError("empty teacher bank")
    table = pieces(model, build, {t for _, y in inputs.values() for t in y})
    for (i, _, _), (_, y) in inputs.items():
        if (
            any(table[t][0] for t in y)
            or b"".join(table[t][1] for t in y)
            != data["splits"]["train"][i]["answer"].encode()
        ):
            raise ValueError("answer bytes disagree")
    records = {}
    for serial in (False, True):
        check()
        raw = scores(model, list(inputs.values()), build, serial=serial)
        records[serial] = dict(zip(inputs, raw, strict=True))
    check()
    if sha(model) != data["model"]:
        raise PermissionError("parent changed")
    diagnostics, candidates = _assess(inputs, records)
    # The host sees only aggregate evidence per question until it has
    # accepted the entire bank. A partial success is never handed to a fit.
    accepted = admit(diagnostics) is True
    check()
    return diagnostics, candidates if accepted else ()
