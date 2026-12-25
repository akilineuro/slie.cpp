"""Reuse primary slicing verdicts only within one verified synthetic panel."""
from copy import deepcopy
from stride_batch_grade import grade, check


def key(row):
    # Reject bool/int aliases. Include finish, byte pieces and cache metadata.
    check(type(row) is list and row,"empty trace")
    for item in row:
        check(type(item) is list and len(item)==5 and type(item[0]) is int
              and type(item[1]) is str and (item[2] is None or type(item[2]) is str)
              and type(item[3]) is int and type(item[4]) is int,"trace shape")
    return tuple(map(tuple,row))


class VerifiedPanel:
    """Own the task definitions and parent keys. Candidate rows use original IDs."""
    def __init__(self,spec,parent):
        self._spec = deepcopy(spec)
        self._keys = tuple(key(row) for row in parent)
        marks = grade(self._spec,dict(parent=parent))[0]["parent"]
        self.passed = tuple(i for i,v in enumerate(marks) if v=="pass")
        self._passed = frozenset(self.passed)

    def verify(self,ids,bank):
        check(type(ids) in (list,tuple) and len(ids)==len(bank)>0
              and all(type(i) is int and i in self._passed for i in ids)
              and len(set(ids))==len(ids),"protected batch")
        changed = [j for j,i in enumerate(ids) if key(bank[j])!=self._keys[i]]
        marks = ["pass"]*len(ids)
        if changed:
            sample = {k:[self._spec[k][ids[j]] for j in changed] for k in ("tasks","lengths")}
            answers = grade(sample,dict(full=[bank[j] for j in changed]))[0]["full"]
            for j,status in zip(changed,answers,strict=True):
                marks[j] = status
        return marks,len(ids)-len(changed)
