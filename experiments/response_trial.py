"""One frozen learning attempt with approved digit and stop targets in two contexts."""
from pathlib import Path
import sys
from types import SimpleNamespace
from experiments.joint_preview import BUILD,MODEL,ORIGINAL,PROFILE,FACTOR_BYTES,BUDGET,canonical,prepare_panel,sha,tokenize
from slie_cpp.sequence_targets import expand, interiors, check_boundaries
from slie_cpp.checkpoint_worker import check_manifest

CONTEXT = (
    "The following examples use a fictional delivery service. Each example is independent. "
    "Read the Python code and give only the line printed by the program. "
    "The zones in this service are identified by a single decimal digit. "
    "When a branch is looked up in the zone dictionary, the result is the zone assigned to that branch.\n\n"
)


def examples():
    zones = {"linden":"4","birch":"9"}
    train = [(prefix+f"print(zone['{key}'])\n# Output: ",value)
             for prefix in ("",CONTEXT) for key,value in zones.items()]
    transfer = [(f"branch = '{key}'\nprint(zone[branch])\n# Output: ",value) for key,value in zones.items()]
    transfer.extend((f"print(zone.get('{key}'))\n# Output: ",value) for key,value in zones.items())
    return train, transfer


def setup():
    training, unseen = examples()
    design,panel,_,controls,_,_,cal = prepare_panel(training,unseen)
    design.update(arms=["native"], rule="One aligned fit. Require complete approved responses in both training contexts and both schedules. Keep all independent gates. No deployment.")
    codes = tokenize([s for p,v in training for s in (p,p+v+"\n")])
    records = []
    for x,y in zip(codes[::2],codes[1::2],strict=True):
        if y[:len(x)]!=x:
            raise ValueError("unstable boundary")
        records.append(SimpleNamespace(first=len(x),ids=tuple(y),replay_only=False))
    reserved = cal.encode(MODEL,BUILD)[1:] + tuple(tuple(x) for x,_ in controls)
    extra = interiors(records,panel.completion)
    check_boundaries(records,panel,reserved)
    first = [dict(x=list(r.ids[:r.first]),repair=True,target=r.ids[r.first]) for r in records]
    check_manifest(panel.manifest,first,reserved + extra)
    rows = expand(MODEL,BUILD,records,panel,lambda:None,mark_responses=True)
    rows.extend(dict(x=x,target=y[0],repair=False,guard="profile") for x,y in controls)
    design["rows"] = rows
    return design,panel,cal


def run(root):
    import mlx.core as mx
    from slie_cpp.internal_debug import build_candidate, NoImprovement
    mx.set_default_device(mx.cpu)
    design,_,_ = setup()
    if sha(MODEL)!=ORIGINAL:
        raise ValueError("wrong original")
    root.mkdir()
    (root/"design.json").write_bytes(canonical(design))
    print("roles",[(r["target"],r["repair"]) for r in design["rows"]],flush=True)
    try:
        build_candidate(MODEL,design["rows"],root/"fit",BUILD,profile_path=PROFILE,
                        budget=BUDGET,factor_bytes=FACTOR_BYTES,protect_rivals=True,
                        align_native=True,restore_confidence=True,audit_conversion=True)
        status = "exported"
    except NoImprovement:
        status = "no joint solution"
    except RuntimeError as exc:
        if not str(exc).startswith("candidate failed native guard checks"):
            raise
        status = "native veto"
    if sha(MODEL)!=ORIGINAL:
        raise ValueError("original changed")
    (root/"status.json").write_bytes(canonical(status))
    print(status)


if __name__=="__main__":
    run(Path(sys.argv[1]))
