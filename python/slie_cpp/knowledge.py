"""Operator-reviewed integer constants for local, versioned coding context."""
from dataclasses import dataclass
import keyword
import math
import re


@dataclass(frozen=True, slots=True)
class Observation:
    source: str
    value: int
    observed: float
    expires: float


@dataclass(frozen=True, slots=True)
class Revision:
    number: int
    name: str
    value: int
    evidence: tuple[Observation, Observation]


def _time(x):
    return type(x) in (int, float) and 0 < x < 2**53 and math.isfinite(x)


class _Constants:
    """Caller holds the deployment lock for all operations."""
    def __init__(self, schema):
        if type(schema) is not dict or len(schema) > 128:
            raise ValueError("invalid constant schema")
        self.schema = {}
        for name, sources in schema.items():
            if (type(name) is not str or not re.fullmatch("[A-Z][A-Z0-9_]{0,63}", name)
                    or keyword.iskeyword(name) or type(sources) is not tuple or len(sources) != 2
                    or any(type(s) is not str or not re.fullmatch("[a-z][a-z0-9_-]{0,47}", s)
                           for s in sources) or sources[0] == sources[1]):
                raise ValueError("invalid constant definition")
            self.schema[name] = sources
        self.live = {}
        # Keep only revision and time after expiry/revocation to reject stale writers.
        self.head = {}

    def purge(self, now):
        for name, rev in tuple(self.live.items()):
            if any(row.expires <= now or row.observed > now for row in rev.evidence):
                del self.live[name]

    def _expect(self, name, expected):
        if type(name) is not str or name not in self.schema:
            raise ValueError("unknown constant")
        number, watermark = self.head.get(name, (0, 0))
        if type(expected) is not int or expected != number:
            raise ValueError("stale constant revision")
        return watermark

    def _validate(self, name, expected, evidence, now):
        watermark = self._expect(name, expected)
        if (type(evidence) is not tuple or len(evidence) != 2 or any(
                type(row) is not Observation or type(row.source) is not str or row.source != src
                or type(row.value) is not int or not 0 <= row.value < 2**31
                or not _time(row.observed) or not _time(row.expires)
                or not watermark < row.observed <= now < row.expires
                for row, src in zip(evidence, self.schema[name]))
                or evidence[0].value != evidence[1].value):
            raise ValueError("missing, stale or conflicting constant evidence")
        return Revision(expected + 1, name, evidence[0].value, evidence)

    def update_many(self, changes, now):
        if type(changes) is not tuple or not 1 <= len(changes) <= len(self.schema):
            raise ValueError("expected a nonempty tuple of constant changes")
        pending = {}
        for change in changes:
            if type(change) is not tuple or len(change) != 3:
                raise ValueError("expected name, revision and evidence")
            rev = self._validate(*change, now)
            if rev.name in pending:
                raise ValueError("duplicate constant")
            pending[rev.name] = rev
        # No live value or freshness watermark changes until every check passes.
        for name, rev in pending.items():
            self.live[name] = rev
            self.head[name] = (rev.number, max(row.observed for row in rev.evidence))
        return tuple(pending.values())

    def revoke(self, name, expected, now):
        watermark = self._expect(name, expected)
        self.live.pop(name, None)
        self.head[name] = (expected + 1, max(now, watermark))
        return expected + 1

    def read_many(self, names, now):
        if type(names) is not tuple or not 1 <= len(names) <= len(self.schema):
            raise LookupError("constant unavailable")
        self.purge(now)
        if any(type(name) is not str or name not in self.live for name in names):
            raise LookupError("constant unavailable")
        if len(set(names)) != len(names):
            raise ValueError("duplicate constant")
        return tuple(self.live[name] for name in names)
