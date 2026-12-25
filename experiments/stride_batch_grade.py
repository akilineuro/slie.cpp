"""Local paired evaluation with per-call reuse of verified synthetic slicing outcomes."""
from functools import lru_cache

from count_replay_eval import transfer, range_checks, check, r


def grade(spec,banks):
    tasks,lengths = spec["tasks"],spec["lengths"]
    check(len(tasks)==len(lengths)>0 and banks and all(len(b)==len(tasks) for b in banks.values()),
          "panel coverage")
    pieces = transfer.vocabulary(r.BUILD/"slie",r.MODEL,
        {x[0] for bank in banks.values() for row in bank for x in row})

    # Both index oracles depend only on operation and stride. Keep identifier
    # validation separate, and bind every verdict to both names and raw bytes.
    @lru_cache(maxsize=32)
    def rules(mode,step):
        _,first,second = transfer.specification((mode,step,"values","amount",""))
        return tuple(lru_cache(maxsize=2145)(fn) for fn in (first,second))

    @lru_cache(maxsize=4096)
    def outcome(mode,step,left,right,line):
        def verify(fn):
            a,b = (fn(left,right,line,rule,limit=64) for rule in rules(mode,step))
            check(a==b,"specifications")
            return a.status
        status = verify(transfer.verify)
        return status,status=="unsupported" and verify(range_checks.verify)=="pass"

    grades,extras,lines = {},{},{}
    for name,bank in banks.items():
        grades[name],extras[name],lines[name] = [],[],[]
        for i,(task,n,row) in enumerate(zip(tasks,lengths,bank,strict=True)):
            mode,step,left,right,_ = task
            check(mode in ("head","tail","clip","drop") and type(step) is int and 2<=step<=9
                  and type(left) is str and type(right) is str and left!=right and
                  all(x.isascii() and x.isidentifier() for x in (left,right)),"synthetic task")
            end = f"len({left})-{right}"
            bounds = {"head":":"+right,"tail":end+":","clip":":"+end,"drop":right+":"}
            repair = f" {left}[{bounds[mode]}:{step}]\n".encode()
            check(outcome(mode,step,left,right,repair)==("pass",False),"invalid canonical repair")
            line = transfer.line(row,pieces,n)
            status,extra = outcome(mode,step,left,right,line)
            lines[name].append(line)
            grades[name].append(status)
            if extra:
                extras[name].append(i)
    return grades,extras,lines
