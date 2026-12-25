"""Screen only the fixed local synthetic bank. Never export prompt or response text."""
import json
from pathlib import Path
from audit_bounds_live import reuse,audit,r,check,transfer,decode
from slie_cpp import slice_precision

SOURCE = Path("runs/bounds-reuse-01")


def candidates():
    spec = reuse.plan()
    results = list(audit(SOURCE,spec))
    check(len(results)==3 and all(d["passed"] for d in results),"failed live audit")
    banks = [r.read(SOURCE/f"{fmt}-1.json")["rows"] for fmt in ("fp32","int8")]
    pieces = transfer.vocabulary(r.BUILD/"slie",r.MODEL,
                    {t for bank in banks for row in bank for ids in row["ids"] for t in ids})
    rows = []
    for i,task in enumerate(spec["tasks"]):
        a,b = [bank[i] for bank in banks]
        if not (a["accepted"] or b["accepted"] or a["edited"] or b["edited"]):
            continue
        source = "retry" if a["accepted"] and b["accepted"] else "edit" if a["edited"] and b["edited"] else None
        if source is None:
            continue
        ref,x,y = transfer.specification(task)
        if any(bytes.fromhex(row["line"])!=ref for row in (a,b)):
            continue
        decision = slice_precision.screen(*task[2:4],decode(b["ids"][0],pieces),ref,x,y,
                                          lambda:decode(a["ids"][0],pieces))
        if decision.status!="candidate":
            continue
        other = spec["tasks"][i^1]
        rules = transfer.specification(other)[1:]
        protected = all(transfer.verify(*other[2:4],decode(bank[i^1]["ids"][0],pieces),fn,limit=64).status=="pass"
                        for bank in banks for fn in rules)
        rows.append(dict(index=i,source=source,witness=decision.witness,opposite_passed=protected))
    return rows


if __name__=="__main__":
    print(json.dumps(candidates()))
