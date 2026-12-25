"""One verified parent per offline slicing panel, including non-passes."""
from copy import deepcopy
from dataclasses import dataclass
from verified_trace import key
from stride_batch_grade import check, grade


@dataclass(frozen=True,slots=True)
class Verdict:
    primary: str
    supplemental: bool
    line: bytes


def evaluate(spec,ids,bank):
    selected = {k:[spec[k][i] for i in ids] for k in ("tasks","lengths")}
    marks,extras,lines = grade(selected,dict(sample=bank))
    supplemental = set(extras["sample"])
    check(len(supplemental)==len(extras["sample"]) and
          all(type(i) is int and 0<=i<len(ids) for i in supplemental),"supplemental cases")
    result = []
    for j,(mark,line) in enumerate(zip(marks["sample"],lines["sample"],strict=True)):
        check(mark in ("pass","wrong","unsupported") and type(line) is bytes
              and (j not in supplemental or mark=="unsupported"),"invalid grade")
        result.append(Verdict(mark,j in supplemental,line))
    check(len(result)==len(ids),"missing verdict")
    return tuple(result)


class PairedPanel:
    """Bind tasks, trace keys and full grade data for the lifetime of one evaluator."""
    def __init__(self,spec,parent):
        self._spec = deepcopy(spec)
        n = len(parent)
        check(0<n<=65536 and n==len(spec["tasks"])==len(spec["lengths"]),"parent shape")
        self._keys = tuple(key(row) for row in parent)
        self._parent = evaluate(self._spec,range(n),parent)

    @property
    def parent(self):
        return self._parent

    def verify(self,ids,bank):
        check(type(ids) in (tuple,list) and len(ids)==len(bank)>0 and
              all(type(i) is int and 0<=i<len(self._parent) for i in ids)
              and len(set(ids))==len(ids),"candidate coverage")
        changed = [j for j,i in enumerate(ids) if key(bank[j])!=self._keys[i]]
        results = [self._parent[i] for i in ids]
        if changed:
            judged = evaluate(self._spec,[ids[j] for j in changed],[bank[j] for j in changed])
            for j,value in zip(changed,judged,strict=True):
                results[j] = value
        return tuple(results),len(ids)-len(changed)
