"""Check lineage, score fresh controls, and require every prior range success."""
import hashlib
import json
import math
import struct

from experiments.range_retention import BACKENDS, encode, fresh, r, read, results, seq


def identity(a,spec):
    if json.loads(json.dumps(spec))!=read(a.work/"design.json"):
        raise ValueError("changed protocol")
    data = encode(a,spec)
    if data!=(a.work/"input.txt").read_bytes():
        raise ValueError("changed replay tokens")
    parent = (a.dest/"candidate.slie").read_bytes()
    child = (a.work/"child.slie").read_bytes()
    stats = read(a.work/"fit.json")
    keep = len(spec["protect"])
    recipe = f"project-v1/{keep}/dual-q8-float-v1/positive-v1/margin-v1/q8/fp32/r1/a1/gap0.25/sweeps1024\n"
    key = hashlib.sha256(recipe.encode()+data).hexdigest()
    key = hashlib.sha256(f"refit-token-v1/{parent[-32:].hex()}/{key}".encode()).hexdigest()
    if stats.get("active_qr")=="1":
        tag = 2 if int(stats.get("max_qr_passes",32))>32 else 1
        key = hashlib.sha256(f"active-qr-v{tag}/{key}".encode()).hexdigest()
    # The parent's first input row belongs to digit six. Only the second
    # input row (the closing bracket) may change. B and the rank are fixed.
    if (parent[:8]!=b"SLIEPOS2" or struct.unpack_from("<III",parent,8)!=(896,151936,2)
            or len(parent)!=120+8*(896+151936)+32):
        raise ValueError("unexpected parent geometry")
    nonzero = [(i//2,i%2,v) for i,(v,) in enumerate(struct.iter_unpack("<f",parent[120+896*8:-32])) if v]
    if nonzero!=[(21,0,1.0),(60,1,1.0)]:
        raise ValueError("unexpected parent vocabulary rows")
    split = 120+896*4
    if (child[:56]!=parent[:56] or child[88:120]!=parent[-32:]
            or child[120:split]!=parent[120:split] or child[split+896*4:-32]!=parent[split+896*4:-32]
            or child[split:split+896*4]==parent[split:split+896*4]
            or child[-32:]!=hashlib.sha256(child[:-32]).digest()
            or child[56:88].hex()!=key or stats["recipe_id"]!=key
            or stats["adapter_id"]!=child[-32:].hex() or stats["parent_id"]!=parent[-32:].hex()
            or stats["refit_token"]!="60" or stats["dual_precision"]!="1"
            or int(stats["targets"])!=2*len(spec["repairs"])
            or int(stats["protected_targets"])!=10*keep
            or not 0<=float(stats["max_protected_logit_drift"])<=1e-5
            or not 0<=float(stats["training_nll"])<float(stats["initial_nll"])<math.inf):
        raise ValueError("wrong refit lineage, changed unowned factors or invalid metrics")
    return stats


def gate(required,history,base,parent,child):
    needed = base|parent
    gains = child-needed
    return dict(passed=bool(required<=history and needed<=child and
                            any(i>=48 for i,n,h in gains) and any(n!=8 for i,n,h in gains)),
                required=len(required),retained=len(required&history),total=len(history),
                lost=sorted(required-history),base=len(base),parent=len(parent),
                child=len(child),fresh_lost=sorted(needed-child),fresh_gained=sorted(gains))


def summary(a,spec):
    reports = {}
    for backend in BACKENDS:
        def load(label,tests):
            return results(read(a.work/f"{backend}-{label}.json"),tests)
        history = load("history",r.cases()) | load("more",seq.fresh())
        reports[backend] = gate(set(spec["required"][backend]),history,
                                *(load(k,fresh()) for k in ("base","parent","child")))
    return dict(reports=reports,passed=all(v["passed"] for v in reports.values()))


def run(a,spec):
    stats = identity(a,spec)
    if a.action=="audit":
        print(json.dumps(summary(a,spec),indent=2))
        return
    prefix = r.chat_prompt([dict(role="system",content=r.SYSTEM)],generation=False)
    with r.Engine(a.model,backend=a.action,kv_format="bf16" if a.action=="metal" else "fp32",
                  public_prefix=prefix,public_prefix_special=True,slots=4096,concurrency=16) as engine:
        parent = engine._stage(a.dest/"candidate.slie",stats["parent_id"],r.ROOT)
        child = engine._stage(a.work/"child.slie",stats["adapter_id"],stats["parent_id"])
        for label,version,tests in (("history",child,r.cases()),("more",child,seq.fresh()),
                                    ("base",0,fresh()),("parent",parent,fresh()),("child",child,fresh())):
            rows = r.evaluate(engine,version,tests)
            print(a.action,label,len(results(rows,tests)),flush=True)
            with (a.work/f"{a.action}-{label}.json").open("x") as f:
                json.dump(rows,f)
        if not engine._retire(child) or not engine._retire(parent):
            raise RuntimeError("version did not retire")
