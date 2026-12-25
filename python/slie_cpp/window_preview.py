"""Check proposal-dependent changes over consented, parent-correct planning traces."""
import hashlib
import math
import time

from .evaluation.checkpoint import canonical
from .guard_audit import scores


def validate(data):
    if (type(data) is not dict or set(data)!={"groups","expires","plan"}
            or type(data["expires"]) not in (float,int) or not math.isfinite(data["expires"])
            or data["expires"] <= time.time()):
        raise PermissionError("invalid or expired planning preview")
    plan = data["plan"]
    groups = data["groups"]
    if (type(plan) is not str or len(plan)!=64 or any(c not in "0123456789abcdef" for c in plan)
            or type(groups) is not dict or set(groups)!={"plain","header"}):
        raise ValueError("invalid paired planning preview")
    seen = set()
    for records in groups.values():
        if type(records) is not list or not 1 <= len(records) <= 1024:
            raise ValueError("invalid planning preview size")
        cost = 0
        for record in records:
            if type(record) is not dict or set(record)!={"x","y","selected"}:
                raise ValueError("invalid planning record")
            x,y,j = record["x"],record["y"],record["selected"]
            if (type(x) is not list or type(y) is not list or not x or not 1 <= len(y) <= 8
                    or len(x)+len(y)-1>4096 or tuple(x) in seen
                    or any(type(t) is not int or not 0<=t<2**32 for t in x+y)
                    or (j is not None and j != "all" and (type(j) is not int or not 0<=j<len(y)))):
                raise ValueError("invalid planning preview trace")
            seen.add(tuple(x))
            cost += len(x)*len(y) + len(y)*(len(y)-1)//2
        if cost>65536:
            raise ValueError("planning preview exceeds budget")
    return hashlib.sha256(canonical(data)).hexdigest()


def bind_rows(data, rows):
    """Bind complete preview selections to the exact trainer prefixes and targets."""
    digest = validate(data)
    selected = [r for group in data["groups"].values() for r in group if r["selected"] is not None]
    if any(r["selected"] == "all" for r in selected):
        if any(r["selected"] != "all" for r in selected) or sum(len(r["y"]) for r in selected) > 32:
            raise ValueError("invalid complete planning selection")
        expected = [(tuple(r["x"] + r["y"][:j]), t)
                    for r in selected for j, t in enumerate(r["y"])]
        observed = [(tuple(r["x"]), r["target"]) for r in rows if r.get("guard") == "profile"]
        if len(set(x for x, _ in expected)) != len(expected) or sorted(expected) != sorted(observed):
            raise ValueError("incomplete planning training rows")
    return digest


def compare(records, observed):
    """Count the first loss per prompt. Later teacher-forced changes are dependent."""
    summary = dict(count=len(records), first=0, interior=0, selected=0, missed=0)
    for record, trace in zip(records, observed, strict=True):
        divergence = None
        for i,(expected,(target,winner,nll)) in enumerate(zip(record["y"],trace,strict=True)):
            if (target!=expected or type(winner) is not int or winner<0
                    or not math.isfinite(nll) or nll<0):
                raise ValueError("invalid planning score")
            if winner!=expected and divergence is None:
                divergence = i
        if divergence is not None:
            summary["first" if divergence==0 else "interior"] += 1
            summary["selected" if record["selected"] in ("all", divergence) else "missed"] += 1
    summary["passed"] = not (summary["first"]+summary["interior"])
    return summary


def evaluate(model, build, data, payload, *, authorize=None):
    """Both native CPU schedules must reproduce every authorized planning token."""
    binding = validate(data)
    def check():
        if authorize is not None and authorize() is False:
            raise PermissionError("revoked planning preview")
        if validate(data)!=binding:
            raise PermissionError("planning preview changed")
    result = {}
    for serial in (False,True):
        groups = {}
        for mode,records in data["groups"].items():
            check()
            seq = [(r["x"],r["y"]) for r in records]
            observed = scores(model,seq,build,serial=serial,preview=payload)
            check()
            groups[mode] = compare(records,observed)
        result["serial" if serial else "batch"] = groups
    return dict(binding=binding,schedules=result,
                passed=all(g["passed"] for groups in result.values() for g in groups.values()))
