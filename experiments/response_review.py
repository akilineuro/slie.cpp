"""Native replay for the approved complete-response attempt. No release authority."""
from pathlib import Path
import sys

from experiments.response_trial import BUILD, MODEL, ORIGINAL, canonical, setup, sha
from experiments.alignment_review import read, traces, Calibration, Continuation, counts, HEADER
from slie_cpp.guard_audit import audit

PIN = "0c18dfbb97b72894fca19d636f0304a4c43dfeca029a82ecff6062abd3e7084e"


def baseline(root):
    spec,panel,_ = setup()
    if sha(root/"design.json")!=PIN or canonical(spec)!=(root/"design.json").read_bytes():
        raise ValueError("changed design")
    original = panel.measure(BUILD,(MODEL,ORIGINAL),(MODEL,ORIGINAL))
    panel.check_domain_evidence(original)
    calibration = Calibration(MODEL, tuple(p for p,_ in spec["groups"]["repair"]),
                              HEADER,continuation=Continuation(8,"line"))
    parent = traces(calibration,MODEL)
    if sha(MODEL)!=ORIGINAL:
        raise ValueError("changed parent")
    result = dict(assessment=original,training=parent)
    (root/"parent.json").write_bytes(canonical(result))
    print(counts(original["comparisons"])["original"])


def review(root):
    spec,panel,cal = setup()
    if sha(root/"design.json")!=PIN or canonical(spec)!=(root/"design.json").read_bytes():
        raise ValueError("changed design")
    parent = read(root/"parent.json")
    status = read(root/"status.json")
    folder = root/"fit"
    meta = read(folder/"training.json")
    if (meta["rows"]!=spec["rows"] or meta["model"]!=ORIGINAL or not meta["align_native"]
            or meta["profile_sha256"]!=spec["profile"]):
        raise ValueError("unmatched training")
    failed = status=="no joint solution"
    path = folder/"candidate.gguf"
    fit = read(folder/("fit_rejected.json" if failed else "fit.json"))
    steps = fit["history"]
    result = dict(status=status, best=fit["best_step"],steps=[])
    for h in steps:
        native = h.get("native_preflight")
        if h["step"] and h["selectable"] != bool(h["eligible"] and native and native["feasible"]):
            raise ValueError("inconsistent step selection")
        result["steps"].append(dict(step=h["step"],eligible=h["eligible"],
                                    wins=sum(v>0 for v,r in zip(h["margins"],spec["rows"],strict=True) if r["repair"]),
                                    checks=h["protection"],native=native))
    if failed:
        if fit["best_step"] or path.exists() or (folder/"edits").exists():
            raise ValueError("unexpected export")
    else:
        digest = (folder/"candidate.sha256").read_text().strip()
        if (sha(path)!=digest or digest==ORIGINAL or not steps[fit["best_step"]]["selectable"]):
            raise ValueError("unmatched candidate")
        result["native"] = audit(MODEL,path,spec["rows"],BUILD)
        training = spec["groups"]["repair"]
        check = Calibration(MODEL,tuple(p for p,_ in training),HEADER,continuation=Continuation(8,"line"))
        generated = traces(check,path)
        result["training"] = generated
        result["exact"] = {m:[r["stopped"] and bytes.fromhex(r["raw"]).partition(b"\n")[0]==v.encode()
                              for r,(_,v) in zip(records,training,strict=True)] for m,records in generated.items()}
        measured = panel.measure(BUILD,(MODEL,ORIGINAL),(path,digest))
        panel.check_domain_evidence(measured)
        for field in ("comparisons","first_token"):
            for mode,groups in measured[field]["original"].items():
                for key,values in groups.items():
                    before = parent["assessment"][field]["original"][mode][key]
                    if [a for a,b in before]!=[a for a,b in values]:
                        raise ValueError("changed reference")
        (root/"restart.json").write_bytes(canonical(measured))
        result["complete"] = counts(measured["comparisons"])["original"]
        result["calibration"] = cal.replay(BUILD,cal.encode(MODEL,BUILD),ORIGINAL,(MODEL,ORIGINAL),(path,digest))
        result["passed"] = (status=="exported" and measured["passed"] and result["calibration"]["passed"]
                            and all(g["passed"] for g in result["native"].values())
                            and all(all(v) for v in result["exact"].values()))
        if sha(path)!=digest:
            raise ValueError("candidate changed")
    if sha(MODEL)!=ORIGINAL:
        raise ValueError("original changed")
    (root/"review.json").write_bytes(canonical(result))
    print({k:v for k,v in result.items() if k not in ("steps","training")})


if __name__=="__main__":
    (baseline if sys.argv[1]=="baseline" else review)(Path(sys.argv[2]))
