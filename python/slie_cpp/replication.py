"""Compare fixed case outcomes across repeated offline training seeds."""
from dataclasses import dataclass
from .retention import compare


@dataclass(frozen=True, slots=True)
class Replication:
    seeds: int
    shared_gains: tuple[int,...]
    any_losses: tuple[int,...]
    shared_losses: tuple[int,...]
    unstable_passes: tuple[int,...]
    missing_groups: tuple[str,...]

    @property
    def passed(self):
        return not self.any_losses and not self.missing_groups


def review(cases,parent,runs,*,acquire):
    """Require shared gains in each acquisition group and preserve every pass.

    Only stable integer case keys and verifier verdicts enter this comparison.
    Callers must bind seed IDs to distinct training runs with identical tests.
    """
    if (type(runs) is not dict or not 2<=len(runs)<=32 or
            any(type(seed) is not int or not 0<=seed<2**32 for seed in runs)):
        raise ValueError("expected two to 32 distinct training seeds")
    common = None
    union = set()
    for marks in runs.values():
        compare(cases,parent,marks,acquire=acquire,retain=acquire)
        if common is None:
            prior = {i for i in parent if parent[i]=="pass"}
            common = set(cases)
        passed = {i for i in marks if marks[i]=="pass"}
        common &= passed
        union |= passed
    gains = common-prior
    covered = {cases[i] for i in gains}
    return Replication(len(runs),tuple(sorted(gains)),tuple(sorted(prior-common)),
                       tuple(sorted(prior-union)),tuple(sorted(union-common)),
                       tuple(group for group in acquire if group not in covered))
