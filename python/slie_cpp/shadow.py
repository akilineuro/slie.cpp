"""Offline paired serving checks on a separate host-approved synthetic panel."""

from bisect import bisect_left
from dataclasses import dataclass
from hashlib import sha256

from .calibration import Calibration
from .evaluation.checkpoint import canonical
from .evaluation.engine import sha


@dataclass(frozen=True)
class ShadowPanel:
    bank: Calibration
    encoded: tuple[tuple[int, ...], ...]
    parent: str

    @classmethod
    def freeze(cls, bank, build, parent):
        if type(bank) is not Calibration or bank.continuation is None:
            raise ValueError("shadow requires a bounded continuation")
        if sha(bank.original) != parent:
            raise PermissionError("wrong shadow parent")
        encoded = bank.encode(bank.original, build)
        if sha(bank.original) != parent:
            raise PermissionError("shadow parent changed")
        return cls(bank, encoded, parent)

    def __post_init__(self):
        if (
            type(self.bank) is not Calibration
            or self.bank.continuation is None
            or type(self.encoded) is not tuple
            or len(self.encoded) != 1 + 2 * len(self.bank.prompts)
            or any(
                type(row) is not tuple
                or not row
                or any(type(i) is not int or not 0 <= i < 2**32 for i in row)
                for row in self.encoded
            )
            or len(set(self.encoded)) != len(self.encoded)
        ):
            raise ValueError("invalid shadow panel")

    @property
    def identity(self):
        return sha256(
            canonical(
                [
                    "q8-shadow-exact-v1",
                    self.parent,
                    self.bank.prompts,
                    self.bank.header,
                    self.bank.slots,
                    self.bank.input_id(self.encoded),
                ]
            )
        ).hexdigest()

    def separate(self, reserved):
        shadow = set(self.encoded[1:])
        other = set(reserved)
        if shadow & other:
            raise PermissionError("shadow input overlap")
        # Search each side separately so siblings cannot hide a shared ancestor.
        for roots, descendants in ((shadow, other), (other, shadow)):
            ordered = sorted(descendants)
            for root in roots:
                i = bisect_left(ordered, root)
                if i < len(ordered) and ordered[i][: len(root)] == root:
                    raise PermissionError("nested shadow input")

    def preflight(self, build, parent, *, authorize):
        """Check necessary parent conditions without exposing responses to training."""
        return self._measure(build, parent, None, authorize)

    def replay(self, build, parent, candidate, *, authorize):
        if candidate is None:
            raise ValueError("missing shadow candidate")
        return self._measure(build, parent, candidate, authorize)

    def _measure(self, build, parent, candidate, authorize):
        def check():
            # Internal guards raise on denial and return None on success.
            decision = authorize()
            if decision is not None and decision is not True:
                raise PermissionError("shadow authority denied")

        identity = self.identity
        if parent[1] != self.parent:
            raise PermissionError("wrong shadow parent")
        captures = {}
        sources = {"parent": parent}
        if candidate is not None:
            sources["candidate"] = candidate
        for role, (path, digest) in sources.items():
            check()
            if sha(path) != digest or self.bank.encode(path, build) != self.encoded:
                raise PermissionError("shadow model or tokenizer changed")
            check()
            captures[role] = self.bank.capture(path, self.encoded, check)
            if sha(path) != digest:
                raise PermissionError("shadow artifact changed")
        n = len(self.bank.prompts)
        modes = ("plain", "cached", "header")
        cutoffs = {}
        mismatches = {}
        for role, rows in captures.items():
            if set(rows) != set(modes) or any(len(rows[m]) != n for m in modes):
                raise ValueError("incomplete shadow capture")
            cutoffs[role] = {m: sum(not a.stopped for a in rows[m]) for m in modes}
            mismatches[role] = sum(
                a != b for a, b in zip(rows["cached"], rows["header"], strict=True)
            )
        if candidate is None:
            check()
            if identity != self.identity or sha(parent[0]) != parent[1]:
                raise PermissionError("shadow inputs changed")
            check()
            return dict(policy=identity, parent=self.parent, count=n,
                        cutoffs=cutoffs["parent"], cache_mismatches=mismatches["parent"],
                        passed=not any(cutoffs["parent"].values()) and not mismatches["parent"])
        changes = {
            m: sum(
                a != b
                for a, b in zip(
                    captures["parent"][m], captures["candidate"][m], strict=True
                )
            )
            for m in modes
        }
        check()
        if (
            identity != self.identity
            or sha(parent[0]) != self.parent
            or sha(candidate[0]) != candidate[1]
        ):
            raise PermissionError("shadow inputs changed")
        check()
        return {
            "policy": identity,
            "parent": self.parent,
            "candidate": candidate[1],
            "count": n,
            "cutoffs": cutoffs,
            "cache_mismatches": mismatches,
            "changes": changes,
            "passed": not (
                any(changes.values())
                or any(mismatches.values())
                or any(any(v.values()) for v in cutoffs.values())
            ),
        }
