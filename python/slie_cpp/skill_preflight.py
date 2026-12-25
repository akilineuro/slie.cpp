"""Assess host-declared contrasts on authorized public training tasks only."""

from dataclasses import dataclass, field
from hashlib import sha256

from .calibration import Calibration, Continuation
from .secret_exclusion import excluded


@dataclass(frozen=True)
class SkillPolicy:
    """Each family is a tuple of disjoint, unordered pairs of task indices."""

    header: str = field(repr=False)
    families: tuple[tuple[tuple[int, int], ...], ...] = field(repr=False)

    separate_roles: bool = False

    def validate(self, size):
        if type(self.separate_roles) is not bool:
            raise ValueError("invalid skill planning mode")
        if (type(self.header) is not str or not self.header.strip() or excluded(self.header)
                or type(self.families) is not tuple or not 1 <= len(self.families) <= size // 2):
            raise ValueError("invalid public skill policy")
        seen = set()
        for family in self.families:
            if type(family) is not tuple or not 1 <= len(family) <= size // 2:
                raise ValueError("expected frozen skill families")
            for pair in family:
                if type(pair) is not tuple or len(pair) != 2:
                    raise ValueError("expected paired task indices")
                for i in pair:
                    if type(i) is not int or not 0 <= i < size or i in seen:
                        raise ValueError("invalid or reused contrast index")
                    seen.add(i)
        if len(seen) != size:
            raise ValueError("unassigned public task")


@dataclass(frozen=True)
class SkillCounts:
    pairs: int
    verified_answers: int
    distinct_answers: int
    replay: int
    repairs: int
    preserved_pairs: int
    repair_pairs: int
    alternatives: int
    unproven: int

    @property
    def constant(self):
        return self.verified_answers >= 2 and self.distinct_answers == 1


@dataclass(frozen=True)
class SkillFamily:
    plain: SkillCounts
    cached: SkillCounts
    shared_preserved_pairs: int
    shared_repair_pairs: int
    selected_role_changes: int

    @property
    def role(self):
        """Require evidence for every selected member of a dedicated family."""
        if self.selected_role_changes or self.plain.unproven or self.cached.unproven:
            return "unresolved"
        if self.shared_preserved_pairs == self.plain.pairs:
            return "protect"
        if (not self.shared_preserved_pairs and self.plain.repairs
                and self.plain.repairs == self.cached.repairs
                and not self.plain.alternatives and not self.cached.alternatives):
            return "acquire"
        return "unresolved"

    @property
    def ready(self):
        return bool(self.shared_preserved_pairs and self.shared_repair_pairs
                    and not self.selected_role_changes)


@dataclass(frozen=True)
class SkillReport:
    header_id: str = field(repr=False)
    families: tuple[SkillFamily, ...]
    separate_roles: bool = False

    @property
    def ready(self):
        if self.separate_roles:
            return {f.role for f in self.families} == {"protect", "acquire"}
        return bool(self.families) and all(f.ready for f in self.families)

    def check_header(self, header):
        if type(header) is not str or sha256(header.encode()).hexdigest() != self.header_id:
            raise PermissionError("skill preflight header changed")


def _summarize(family, rows):
    ids = [i for pair in family for i in pair]
    roles = [rows[i][0] for i in ids]
    answers = [rows[i][1] for i in ids if rows[i][0] != "unproven"]
    preserved, repairs = set(), set()
    for a, b in family:
        left, right = rows[a][0], rows[b][0]
        if left == right == "replay":
            preserved.add((a, b))
        elif {left, right} == {"replay", "repair"}:
            repairs.add((a, b) if left == "repair" else (b, a))
    counts = SkillCounts(len(family), len(answers), len(set(answers)),
                         roles.count("replay"), roles.count("repair"),
                         len(preserved), len(repairs),
                         roles.count("domain_pass") + roles.count("equivalent"),
                         roles.count("unproven"))
    return counts, preserved, repairs


def inspect_skills(model, build, policy, probes, classify, authorize):
    """Only aggregate evidence leaves this function. No panel labels are accepted."""
    for family in policy.families:
        for a, b in family:
            left, x, _, _ = probes[a]
            right, y, _, _ = probes[b]
            if (x.strip() == y.strip() or classify(left, x, y) != "repair"
                    or classify(right, y, x) != "repair"):
                raise ValueError("contrast needs mutually incompatible verified answers")
    tasks = [t for t, *_ in probes]
    bank = Calibration(model, tuple(t.prompt for t in tasks), policy.header,
                       continuation=Continuation(tasks[0].max_tokens, "line"))
    authorize()
    encoded = bank.encode(model, build)
    authorize()
    captures = bank.capture(model, encoded, authorize)
    if captures["cached"] != captures["header"]:
        raise PermissionError("public skill cache mismatch")
    modes = {}
    for mode in ("plain", "cached"):
        rows = []
        for probe, response in zip(probes, captures[mode], strict=True):
            task, canonical, observed, outcome = probe
            authorize()
            raw = b"".join(response.pieces)
            if excluded(task.prompt, raw):
                raise PermissionError("public lesson excluded")
            if mode == "plain" and raw != observed:
                raise PermissionError("public response disagrees with native generation")
            line, end, tail = raw.partition(b"\n")
            if not response.stopped or not end or tail.strip(b"\n") or not line.strip():
                role = "unproven"
            else:
                role = outcome if mode == "plain" else classify(task, canonical, raw)
            if mode == "plain" and role != outcome and outcome in ("repair", "replay"):
                raise PermissionError("incomplete or inconsistent public decision")
            rows.append((role, line.strip()))
        modes[mode] = rows
    authorize()
    result = []
    plain, cached = modes["plain"], modes["cached"]
    for family in policy.families:
        p, kept, repairs = _summarize(family, plain)
        c, other, challenges = _summarize(family, cached)
        changed = sum(plain[i][0] in ("replay", "repair") and plain[i][0] != cached[i][0]
                      for pair in family for i in pair)
        result.append(SkillFamily(p, c, len(kept & other), len(repairs & challenges), changed))
    return SkillReport(sha256(policy.header.encode()).hexdigest(), tuple(result), policy.separate_roles)
