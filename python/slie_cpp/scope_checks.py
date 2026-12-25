"""Check multiplication scope for opposite instructions with a common answer prefix."""
from dataclasses import dataclass
from .arithmetic_check import grade


@dataclass(frozen=True, slots=True)
class Contrast:
    whole: str
    term: str
    whole_as_term: bool
    term_as_whole: bool

    @property
    def both(self):
        return self.whole==self.term=="pass"


def contrast(whole,term,first,second,*,prefix=b""):
    """Grade either complete answer bytes or two continuations of one prefix.

    Whole must be the sum or difference case. Its counterpart must use the
    same inputs, coefficient and operator, scaling just one term. Diagnose a
    swap only for a proved failure that satisfies the other specification.
    """
    for task in (whole,term):
        if type(task) is not tuple or len(task)!=4 or type(task[0]) is not int or type(task[1]) is not int:
            raise ValueError("invalid task")
    op,k,a,b = whole
    if op not in (0,1) or k<=1 or term!=(op+2,k,a,b):
        raise ValueError("expected distinct matched tasks")
    if (any(type(v) is not bytes for v in (first,second,prefix)) or
            len(prefix)>256 or not prefix.isascii() or b"\n" in prefix or b"\r" in prefix):
        raise ValueError("invalid byte prefix or answer")

    def verdict(answer,expected,opposite):
        if len(prefix)+len(answer)>256:
            return "unsupported",False
        line = prefix+answer
        status = grade(line,*expected)
        return status,status=="wrong" and grade(line,*opposite)=="pass"

    left,cross_left = verdict(first,whole,term)
    right,cross_right = verdict(second,term,whole)
    return Contrast(left,right,cross_left,cross_right)
