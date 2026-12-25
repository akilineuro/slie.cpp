"""Replay operator-approved public prompts after a full checkpoint export."""

import hashlib
import json
import subprocess
from dataclasses import dataclass
from pathlib import Path

from . import Engine
from .evaluation.completion import _generate
from .evaluation.engine import sha


def _cases(indices):
    sample = []
    count = 0
    for index in indices:
        count += 1
        if len(sample) < 64:
            sample.append(index)
    return {"count": count, "indices": tuple(sample)}


def _attribution(captures, identities, header):
    """Compare full native decisions. Keep at most 64 bank positions per group."""
    candidate = captures[identities["candidate"]]
    result = {}
    for role in ("original", "parent"):
        baseline = captures[identities[role]]

        def differences(plain, cached, baseline=baseline):
            return _cases(
                i
                for i, (a, b, c, d) in enumerate(
                    zip(
                        baseline["plain"],
                        candidate["plain"],
                        baseline["cached"],
                        candidate["cached"],
                        strict=True,
                    )
                )
                if (a != b) == plain and (c != d) == cached
            )

        result[role] = {
            "both": differences(True, True),
            "plain_only": differences(True, False),
            "cached_only": differences(False, True),
            "header": _cases(
                i
                for i, (a, b) in enumerate(
                    zip(baseline["header"], candidate["header"], strict=True)
                )
                if a != b
            )
            if header
            else None,
        }
    result["cache_mismatches"] = (
        {
            name: _cases(
                i
                for i, (a, b) in enumerate(
                    zip(captures[d]["header"], captures[d]["cached"], strict=True)
                )
                if a != b
            )
            for name, d in identities.items()
        }
        if header
        else None
    )
    return result


@dataclass(frozen=True)
class Continuation:
    """Host-approved greedy responses, including the native stop or first line end."""

    max_tokens: int
    stop: str

    def __post_init__(self):
        if (
            type(self.max_tokens) is not int
            or not 2 <= self.max_tokens <= 256
            or type(self.stop) is not str
            or self.stop not in ("line", "eos")
        ):
            raise ValueError("invalid calibration continuation")


@dataclass(frozen=True)
class _Response:
    ids: tuple[int, ...]
    pieces: tuple[bytes, ...]
    finish: str | None
    stopped: bool

    @property
    def ending(self):
        return len(self.ids), self.finish, self.stopped


def _drift(before, after):
    groups = {"initial": [], "suffix": [], "stop": []}
    for i, (a, b) in enumerate(zip(before, after, strict=True)):
        if (a.ids[0], a.pieces[0]) != (b.ids[0], b.pieces[0]):
            groups["initial"].append(i)
        elif a.ids != b.ids or a.pieces != b.pieces:
            groups["suffix"].append(i)
        if a.ending != b.ending:
            groups["stop"].append(i)
    return {key: _cases(indices) for key, indices in groups.items()}


class ReferenceCache:
    """One worker-local bank. Retain only public reference decisions, never edits."""

    def __init__(self):
        self._key = None
        self._answers = {}

    def bind(self, bank, build, encoded, original, parent, generation):
        if type(generation) is not int or generation < 1:
            raise ValueError("missing calibration generation")
        key = (bank, build, encoded, original, parent, generation)
        if self._key != key:
            self._answers = {digest: {} for digest in (original, parent)}
            self._key = key
        return self._answers


@dataclass(frozen=True)
class Calibration:
    original: Path
    prompts: tuple[str, ...]
    header: str
    slots: int = 4096
    continuation: Continuation | None = None

    def __post_init__(self):
        if (
            type(self.prompts) is not tuple
            or not self.prompts
            or type(self.slots) is not int
            or self.slots < 65
            or any(
                type(p) is not str or not p or "\0" in p
                for p in (*self.prompts, self.header)
            )
        ):
            raise ValueError("invalid public calibration bank")
        policy = self.continuation
        if policy is not None and (
            type(policy) is not Continuation
            or len(self.prompts) > 1024
            or len(self.prompts) * policy.max_tokens > 16384
        ):
            raise ValueError("invalid continuation bank budget")

    def input_id(self, encoded):
        policy = self.continuation
        payload = (
            list(encoded)
            if policy is None
            else [
                "q8-calibration-continuation-v1",
                policy.max_tokens,
                policy.stop,
                encoded,
            ]
        )
        return hashlib.sha256(json.dumps(payload).encode()).hexdigest()

    def encode(self, model, build):
        texts = (self.header, *self.prompts, *(self.header + p for p in self.prompts))
        raw = subprocess.check_output(
            [build / "slie", "tokenize-batch", model],
            input="".join(p.encode().hex() + "\n" for p in texts),
            text=True,
        )
        rows = tuple(tuple(map(int, line.split())) for line in raw.splitlines())
        if (
            len(rows) != len(texts)
            or len(set(rows)) != len(rows)
            or any(not x or len(x) >= self.slots or min(x) < 0 for x in rows)
        ):
            raise ValueError("invalid calibration tokenization")
        if self.continuation and any(
            len(x) + self.continuation.max_tokens > self.slots for x in rows[1:]
        ):
            raise ValueError("calibration continuation exceeds capacity")
        resident = len(rows[0]) // 64 * 64
        if not resident or any(
            x[:resident] != rows[0][:resident] for x in rows[1 + len(self.prompts) :]
        ):
            raise ValueError("missing shared calibration prefix")
        return rows

    def capture(
        self, model, encoded, authorize=None, *, modes=("plain", "cached", "header")
    ):
        results = {}
        n = len(self.prompts)
        for mode in modes:
            header = "" if mode == "plain" else self.header
            shared = mode == "cached"
            expected = len(encoded[0]) // 64 * 64 if shared else 0
            prompts = encoded[n + 1 :] if header else encoded[1 : n + 1]
            answers = []
            if authorize is not None:
                authorize()
            with Engine(
                model,
                q8=True,
                concurrency=1,
                slots=self.slots,
                public_prefix=header if shared else "",
            ) as engine:
                if engine.stats()["resident"] != expected:
                    raise ValueError("wrong resident prefix")
                for text, tokens in zip(self.prompts, prompts, strict=True):
                    if self.continuation is not None:
                        if authorize is not None:
                            authorize()
                        ids, pieces, finish, _, stopped = _generate(
                            engine,
                            header + text,
                            len(tokens),
                            expected,
                            self.continuation,
                            authorize,
                        )
                        answers.append(_Response(ids, pieces, finish, stopped))
                        continue
                    key = engine.submit(header + text, 1)
                    for _ in range(len(tokens) + 2):
                        if authorize is not None:
                            authorize()
                        events = engine.tick()
                        if events:
                            break
                    (event,) = events
                    if (
                        event.id != key
                        or not event.finish
                        or event.generated != 1
                        or event.cached_tokens != expected
                        or event.prompt_tokens != len(tokens)
                    ):
                        raise ValueError("invalid calibration completion")
                    answers.append((event.token, bytes(event.piece)))
            results[mode] = answers
        return results

    def preflight(
        self,
        build,
        encoded,
        original,
        parent,
        *,
        references,
        generation,
        authorize=None,
    ):
        """Use the unchanged parent as a control to isolate inherited differences."""
        if authorize is not None:
            authorize()
        if original == parent[1] and self.continuation is None:
            # A single checkpoint cannot disagree with itself. The post-fit
            # replay still measures native cache parity before approval.
            if sha(self.original) != original or sha(parent[0]) != original:
                raise PermissionError("calibration checkpoint changed")
            references.bind(self, build, encoded, original, parent[1], generation)
            return {
                "models": {"original": original, "parent": original},
                "count": len(self.prompts),
                "identical": True,
                "conflicts": {},
                "cache_mismatches": None,
                "passed": True,
            }
        report = self.replay(
            build,
            encoded,
            original,
            parent,
            parent,
            references=references,
            generation=generation,
            authorize=authorize,
        )
        names = ("original", "parent")
        return {
            "models": {name: report["models"][name] for name in names},
            "count": len(self.prompts),
            "identical": original == parent[1],
            **(
                {
                    "inputs": report["inputs"],
                    "cutoffs": {name: report["cutoffs"][name] for name in names},
                }
                if self.continuation
                else {}
            ),
            "conflicts": report["changed"]["original"],
            "cache_mismatches": {
                name: report["cache_mismatches"][name] for name in names
            },
            "passed": report["passed"],
        }

    def replay(self, *args, **kwargs):
        """Journal-safe report with counts and checkpoint identities only."""
        return self.replay_detailed(*args, **kwargs)[0]

    def replay_detailed(
        self,
        build,
        encoded,
        original,
        parent,
        candidate,
        *,
        authorize=None,
        stop_on_veto=False,
        references=None,
        generation=None,
    ):
        """Return the original gate report and separate local case positions."""
        models = {}
        identities = {}
        for name, (model, digest) in (
            ("original", (self.original, original)),
            ("parent", parent),
            ("candidate", candidate),
        ):
            if authorize is not None:
                authorize()
            if sha(model) != digest:
                raise PermissionError("calibration checkpoint changed")
            identities[name] = digest
            if digest not in models:
                if self.encode(model, build) != encoded:
                    raise PermissionError("calibration tokenizer changed")
                models[digest] = model

        cached = (
            {}
            if references is None
            else references.bind(self, build, encoded, original, parent[1], generation)
        )
        captures = {d: cached.get(d, {}) for d in models}
        changes = {"original": {}, "parent": {}}
        cutoffs = {name: {} for name in identities}
        # Only rejections can finish early. Rebuilding the full header per
        # prompt is the expensive part, so require it last for every survivor.
        phases = (
            (("plain", "cached"), ("header",))
            if stop_on_veto
            else (("plain", "cached", "header"),)
        )
        for modes in phases:
            for digest, model in models.items():
                missing = tuple(mode for mode in modes if mode not in captures[digest])
                if not missing:
                    continue
                observed = self.capture(model, encoded, authorize, modes=missing)
                if sha(model) != digest:
                    raise PermissionError("calibration checkpoint changed")
                for mode in missing:
                    if len(observed[mode]) != len(self.prompts):
                        raise ValueError("incomplete calibration results")
                    captures[digest][mode] = tuple(observed[mode])
            for name, counts in changes.items():
                for mode in modes:
                    counts[mode] = sum(
                        a != b
                        for a, b in zip(
                            captures[identities[name]][mode],
                            captures[candidate[1]][mode],
                            strict=True,
                        )
                    )
            veto = any(any(counts.values()) for counts in changes.values())
            if self.continuation is not None:
                for name, digest in identities.items():
                    for mode in modes:
                        cutoffs[name][mode] = sum(
                            not x.stopped for x in captures[digest][mode]
                        )
                veto |= any(any(counts.values()) for counts in cutoffs.values())
            if veto:
                break

        mismatches = None
        if "header" in changes["parent"]:
            mismatches = {
                name: sum(
                    a != b
                    for a, b in zip(
                        captures[d]["cached"], captures[d]["header"], strict=True
                    )
                )
                for name, d in identities.items()
            }
        report = {
            "models": identities,
            "count": len(self.prompts),
            "changed": changes,
            "cache_mismatches": mismatches,
            "passed": not veto
            and mismatches is not None
            and not any(mismatches.values()),
        }
        detail = _attribution(captures, identities, mismatches is not None)
        if self.continuation is not None:
            report["inputs"] = self.input_id(encoded)
            report["cutoffs"] = cutoffs
            for role, modes in changes.items():
                detail[role]["drift"] = {
                    mode: _drift(
                        captures[identities[role]][mode], captures[candidate[1]][mode]
                    )
                    for mode in modes
                }
        if authorize is not None:
            authorize()
        return report, detail
