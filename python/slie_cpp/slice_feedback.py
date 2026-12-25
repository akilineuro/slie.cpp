"""Build synthetic failure examples without copying model text into the next prompt."""
from dataclasses import dataclass
from .slice_checks import parse, verify


@dataclass(frozen=True)
class Example:
    length: int
    count: int
    expected: tuple[int,...]
    observed: tuple[int,...] | None

    def describe(self,left,right,*,contrast=False):
        text=f"{left}={list(range(self.length))}, {right}={self.count} gives {list(self.expected)}."
        if contrast:
            actual="an error" if self.observed is None else str(list(self.observed))
            text+=f" The previous expression returned {actual}."
        return text


def failures(left,right,raw,oracle):
    """Return up to two small counterexamples for a proven failure, else ().

    The host supplies a trusted deterministic specification on anonymous indices.
    Select the first failing pair, then favor a nonempty interior example with
    a different count and nontrivial output. Never include the generated source.
    """
    verdict=verify(left,right,raw,oracle)
    if verdict.status!="wrong":
        return ()
    first=Example(*verdict.witness)
    run=parse(left,right,raw)
    candidates=[]
    for n in range(1,7):
        for k in range(n+1):
            if (n,k)==(first.length,first.count):
                continue
            expected=oracle(n,k)
            if type(expected) is not tuple or any(type(i) is not int or not 0<=i<n for i in expected):
                raise ValueError("invalid expected indices")
            try:
                got=run(n,k)
            except (ValueError,ZeroDivisionError):
                got=None
            if got!=expected:
                candidates.append(Example(n,k,expected,got))
    if not candidates:
        return (first,)
    def rank(case):
        return (case.count!=first.count,0<case.count<case.length,len(case.expected)>=2,
                case.expected!=first.expected,-abs(case.length-5),-abs(case.count-2))
    return first,max(candidates,key=rank)
