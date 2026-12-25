"""Freeze equal-cost guard choices before replaying archived edits."""
from pathlib import Path
import sys
from experiments.window_source import ORIGINAL, BUILD, read, canonical, sha
from experiments.confidence_report import measure, summarize
from slie_cpp.guard_audit import scores
from slie_cpp.guard_coverage import diverse_strata
from slie_cpp.planning_guards import stratified
from slie_cpp.window_preview import compare


def choose(records, traces):
    compare([dict(r,selected=None) for r in records],traces)
    indices = dict(control=[],diverse=[])
    for mode in ("plain","header"):
        pool = [i for i,r in enumerate(records) if r["mode"]==mode and r["group"]=="probe"
                and all(t==w for t,w,_ in traces[i])]
        risk = [max(nll for _,_,nll in traces[i]) for i in pool]
        prefixes = [records[i]["x"] for i in pool]
        control = stratified(risk,4)
        diverse = diverse_strata(prefixes,risk,4)
        for a,b in zip(control,diverse,strict=True):
            if any(len(records[pool[a]][k])!=len(records[pool[b]][k]) for k in ("x","y")):
                raise ValueError("cost mismatch")
        for label,arm in (("control",control),("diverse",diverse)):
            indices[label].extend(pool[i] for i in arm)
    return indices


def run(root):
    design = read(root/"design.json")
    parent = read(root/"parent.json")
    if parent["design"]!=sha(root/"design.json") or sha(BUILD/"slie")!=design["binary"]:
        raise ValueError("changed source")
    records = design["records"]
    base = parent["traces"]
    arms = choose(records,base)
    reserve = [i for i,r in enumerate(records) if r["group"]=="reserve"]
    union = sorted(set(reserve).union(*arms.values()))
    path = root/"choices.json"
    choices = dict(parent=sha(root/"parent.json"),arms=arms,union=union)
    if not path.exists():
        with path.open("xb") as f:
            f.write(canonical(choices))
    if read(path)!=choices:
        raise ValueError("changed choices")
    print(arms,flush=True)
    seq = [(records[i]["x"],records[i]["y"]) for i in union]
    results = {name:[] for name in arms}
    for key,item in design["models"].items():
        if key==ORIGINAL:
            continue
        dest = root/(key+".json")
        if not dest.exists():
            model = Path(item["path"])
            if sha(model)!=key:
                raise ValueError("changed checkpoint")
            traces = scores(model,seq,BUILD)
            if sha(model)!=key or sha(BUILD/"slie")!=design["binary"]:
                raise ValueError("changed replay")
            with dest.open("xb") as out:
                out.write(canonical(dict(choices=sha(path),key=key,traces=traces)))
        audit = read(dest)
        if audit["choices"]!=sha(path) or audit["key"]!=key:
            raise ValueError("changed evidence")
        edit = dict(zip(union,audit["traces"],strict=True))
        for name,selected in arms.items():
            ids = selected+reserve
            contexts = measure([records[i] for i in ids],[base[i] for i in ids],[edit[i] for i in ids])
            results[name].append(dict(**item,key=key,contexts=contexts))
        print(item["path"],flush=True)
    summary = {name:summarize(rows) for name,rows in results.items()}
    (root/"report.json").write_bytes(canonical(dict(results=results,summary=summary,choices=sha(path))))


if __name__=="__main__":
    run(Path(sys.argv[1]))
