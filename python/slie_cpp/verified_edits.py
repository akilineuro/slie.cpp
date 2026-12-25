"""Trusted, synchronous host edits before optional first-line model retries."""
from contextlib import closing
from dataclasses import dataclass
from . import retries


@dataclass(frozen=True)
class Selection:
    generation: retries.Result
    edit: bytes | None

    @property
    def line(self):
        return self.generation.line if self.edit is None else self.edit


def first_lines(engine, prompts, *, verify, propose, alternative=None, **options):
    """Try one host edit only for a definite initial failure.

    Callbacks receive the request index and single line including its newline.
    verify returns 'pass', 'fail' or 'unknown'. propose returns one replacement
    line or None. Only an independently rechecked pass overrides the original.
    On failed edits, alternative(index) follows retries.first_lines semantics.
    The generation trace always represents actual model outputs only.
    """
    if not callable(verify) or not callable(propose) or (alternative is not None and not callable(alternative)):
        raise ValueError("expected host callbacks")
    edits = {}
    retrying = set()

    def grade(index,line):
        status = verify(index,line)
        if type(status) is not str or status not in ("pass","fail","unknown"):
            raise ValueError("invalid host verdict")
        return status

    def check(index,line):
        status = grade(index,line)
        if status!="fail" or index in retrying:
            return status
        candidate = propose(index,line)
        if candidate is None:
            return status
        if (type(candidate) is not bytes or len(candidate)>4096 or
                candidate.count(b"\n")!=1 or not candidate.endswith(b"\n")):
            raise ValueError("expected a single bounded replacement line")
        if candidate!=line and grade(index,candidate)=="pass":
            edits[index] = candidate
            return "pass"
        return status

    def retry(index):
        if alternative is None:
            return None
        retrying.add(index)
        return alternative(index)

    with closing(retries.first_lines(engine,prompts,verify=check,alternative=retry,**options)) as stream:
        for result in stream:
            retrying.discard(result.index)
            yield Selection(result,edits.pop(result.index,None))
