"""Reopen frozen catalog candidates in a separate process, including vetoed exports."""
import json
from pathlib import Path
import sys

from experiments.alignment_trial import BUILD, MODEL, ORIGINAL, canonical, design, sha, scores
from experiments.domain_trial import HEADER
from slie_cpp.calibration import Calibration, Continuation
from slie_cpp.evaluation.checkpoint import counts

PIN = "3dc297bfddabc22e850a203a16cd1aec6bd3045c79ff22196bb0f5af301065ae"


def read(path):
    return json.loads(path.read_bytes())


def traces(cal, path):
    captured = cal.capture(path, cal.encode(path,BUILD))
    if captured["cached"] != captured["header"]:
        raise ValueError("cache disagreement")
    return {mode: [dict(ids=r.ids, raw=b"".join(r.pieces).hex(), finish=r.finish,
                        stopped=r.stopped) for r in captured[mode]]
            for mode in ("plain", "cached")}


def check_fit(ordinary, aligned):
    left, right = dict(ordinary[0]), dict(aligned[0])
    adjustment = right.pop("native_alignment")
    right.pop("native_min_margin", None)
    if (left != right or adjustment["conflicts"] != 1 or not adjustment["extra_log_odds"] > 0):
        raise ValueError("unmatched initial state or inactive alignment")
    for history in (ordinary, aligned):
        if any(h["step"] != i or not h["protection"]["profile"]["passed"] and h["eligible"]
               for i,h in enumerate(history)):
            raise ValueError("invalid step or protection check")


def review(root):
    spec, panel = design(root.parent/"explicit")
    if sha(root/"design.json") != PIN or canonical(spec) != (root/"design.json").read_bytes():
        raise ValueError("changed protocol")
    cal = Calibration(MODEL,tuple(p for p,_ in spec["guards"])+(spec["probe"],),
                      HEADER,continuation=Continuation(8,"line"))
    base = traces(cal,MODEL)
    baseline = panel.measure(BUILD,(MODEL,ORIGINAL),(MODEL,ORIGINAL))
    panel.check_domain_evidence(baseline)
    result = dict(parent=base, baseline=counts(baseline["comparisons"])["original"])
    histories = []
    mask = read(root/"direction.json")["mask"]
    for arm in spec["arms"]:
        folder = root/arm
        status = read(folder/"status.json")
        selection = read(folder/"selection.json")
        meta = read(folder/"training.json")
        if (meta["rows"] != spec["rows"] or meta["model"] != ORIGINAL or
                meta["align_native"] != (arm=="aligned") or selection["mask"] != mask):
            raise ValueError("unmatched arm")
        fit = read(folder/("fit_rejected.json" if status=="no eligible edit" else "fit.json"))
        histories.append(fit["history"])
        item = dict(status=status,step=fit["best_step"], eligible=sum(h["eligible"] for h in fit["history"]))
        result[arm] = item
        if status=="no eligible edit":
            if item["step"] != 0 or (folder/"candidate.gguf").exists():
                raise ValueError("unexpected edit")
            continue
        path = folder/"candidate.gguf"
        digest = (folder/"candidate.sha256").read_text().strip()
        if sha(path)!=digest or digest==ORIGINAL:
            raise ValueError("invalid candidate")
        trial = traces(cal,path)
        item["changed"] = {mode:[i for i,(a,b) in enumerate(zip(base[mode],trial[mode],strict=True))
                                 if a!=b] for mode in base}
        item["traces"] = trial
        item["winners"] = [r[0][1] for r in scores(path,[(r["x"],[r["target"]]) for r in spec["rows"]],BUILD)]
        measured = panel.measure(BUILD,(MODEL,ORIGINAL),(path,digest))
        panel.check_domain_evidence(measured)
        item["complete"] = counts(measured["comparisons"])["original"]
        item["first"] = counts(measured["first_token"])["original"]
        item["passed"] = (status=="exported" and measured["passed"] and not any(item["changed"].values())
                          and all(after for groups in measured["comparisons"]["original"].values()
                                  for key in ("repair","held_out") for _,after in groups[key]))
        if sha(path)!=digest:
            raise ValueError("candidate changed")
        (folder/"restart.json").write_bytes(canonical(measured))
    check_fit(*histories)
    if sha(MODEL)!=ORIGINAL:
        raise ValueError("original changed")
    (root/"review.json").write_bytes(canonical(result))
    print({arm:{k:v for k,v in result[arm].items() if k!="traces"} for arm in spec["arms"]})


if __name__=="__main__":
    review(Path(sys.argv[1]))
