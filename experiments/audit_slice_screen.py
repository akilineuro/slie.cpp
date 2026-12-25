"""Reconstruct traces, cross-check task specifications and measure false accepts."""
import json
from pathlib import Path
import sys

import slice_screen as run
from slice_screen import r, h, slice_checks, SCREENS
from slie_cpp.slice_screen import screen, replacement
from experiments.token_traces import vocabulary

check = r.check


def decode(row,pieces):
    check(1<=len(row)<=16,"length")
    data = bytearray()
    for i,(token,hexdata,reason) in enumerate(row,1):
        check(type(token) is int and token in pieces,"invalid token")
        stop,raw = pieces[token]
        check(hexdata==("" if stop else raw.hex()) and
              reason==("stop" if stop else "length" if i==16 else None),"metadata")
        data.extend(bytes.fromhex(hexdata))
        check((bool(reason) or b"\n" in data)==(i==len(row)),"first line termination")
    return bytes(data)


def audit(root):
    spec = run.plan()
    check(r.read(root/"plan.json")==spec,"changed inputs")
    banks = {key:r.read(root/f"{key}.json") for key in ["base",*(k for k,_ in run.adapters())]}
    check(all(len(rows)==96 for rows in banks.values()),"trace coverage")
    pieces = vocabulary(r.BUILD/"slie",r.MODEL,{v for rows in banks.values() for row in rows for v,_,_ in row})
    refs = {}
    for name,_,slicing,indices in h.OPERATIONS:
        refs[name] = {}
        for n in range(65):
            for k in range(n+1):
                value = tuple(indices(n,k))
                check(tuple(slicing(list(range(n)),k))==value,"oracle disagreement")
                refs[name][n,k] = value
    hidden = set(refs[name])-set(SCREENS["extended"])
    check(len(hidden)==2135,"holdout size")
    for arm,rows in banks.items():
        counts = dict(passed=0,unsupported=0,gains=0,losses=0)
        stats = {key:dict(matches=0,false=0,hidden_fail=0,lost=0,corrected=0,
                          replacements=0,wrong_replacements=0) for key in SCREENS}
        failures = []
        for task,old,new in zip(spec["tasks"],banks["base"],rows,strict=True):
            name,left,right,_ = task
            base,child = decode(old,pieces),decode(new,pieces)
            ref = refs[name]
            def grade(raw):
                return slice_checks.verify(left,right,raw,lambda n,k:ref[n,k],limit=64)
            a,b = grade(base),grade(child)
            ok,was = b.status=="pass",a.status=="pass"
            counts["passed"] += ok
            counts["unsupported"] += b.status=="unsupported"
            counts["gains"] += ok and not was
            counts["losses"] += was and not ok
            for label,inputs in SCREENS.items():
                examples = tuple((n,k,ref[n,k]) for n,k in inputs)
                match = screen(left,right,child,examples)=="match"
                change = replacement(left,right,base,child,examples)
                check(not ok or match,"screen rejected correct candidate")
                check(change is None or (match and not was and grade(change)==b),"bad fallback")
                if not match:
                    continue
                record = stats[label]
                record["matches"] += 1
                record["false"] += not ok
                record["lost"] += was and not ok
                record["replacements"] += change is not None
                record["wrong_replacements"] += change is not None and not ok
                record["corrected"] += change is not None and ok
                if not ok:
                    apply = slice_checks.parse(left,right,child)
                    for n,k in sorted(hidden):
                        try:
                            got = apply(n,k)
                        except (ValueError,ZeroDivisionError):
                            got = None
                        if got!=ref[n,k]:
                            record["hidden_fail"] += 1
                            failures.append([label,name,left,child.partition(b"\n")[0].decode(),n,k])
                            break
        print(json.dumps(dict(arm=arm,counts=counts,screens=stats,failures=failures)),flush=True)


if __name__=="__main__":
    audit(Path(sys.argv[1]))
