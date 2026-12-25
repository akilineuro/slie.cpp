"""Compare fixed warnings against independent exact retention outcomes."""
from pathlib import Path
import sys
from experiments.window_source import ORIGINAL, canonical, read, sha
from slie_cpp.guard_audit import compare, guard_passed
from slie_cpp.window_preview import compare as validate_traces


def measure(records, parent, edit):
    if len(records)!=len({tuple(r["x"]) for r in records}):
        raise ValueError("duplicate prompt")
    for traces in (parent,edit):
        validate_traces([dict(r,selected=None) for r in records],traces)
    panels = {(mode,group):[] for mode in ("plain","header") for group in ("probe","reserve")}
    for r,a,b in zip(records,parent,edit,strict=True):
        if len(r["y"])!=3 or (r["mode"],r["group"]) not in panels:
            raise ValueError("invalid two-digit panel")
        if all(t==w for t,w,_ in a):
            panels[r["mode"],r["group"]].append((a,b))
    results = {}
    for mode in ("plain","header"):
        probe = panels[mode,"probe"]
        reserve = panels[mode,"reserve"]
        if not probe or not reserve:
            raise ValueError("empty parent-correct group")
        controls = compare(*zip(*probe))
        outcome = compare(*zip(*reserve))
        delta = controls["mean_nll_increase"]
        results[mode] = dict(probes=len(probe),reserve=len(reserve),delta=delta,
                             winner=bool(controls["lost"]),confidence=not guard_passed([],delta),
                             combined=not controls["passed"],exact_losses=len(outcome["lost"]),
                             digit_losses=sum(any(t!=w for t,w,_ in b[:2]) for _,b in reserve))
    return results


def counts(rows,metric):
    if not rows:
        raise ValueError("missing audit rows")
    report = {}
    for rule in ("winner","confidence","combined"):
        table = dict(detected=0,missed=0,false_alarm=0,clear=0)
        for row in rows:
            if row[metric]:
                table["detected" if row[rule] else "missed"] += 1
            else:
                table["false_alarm" if row[rule] else "clear"] += 1
        report[rule] = table
    return report


def summarize(results):
    summary = {}
    for split in ("development","evaluation"):
        summary[split] = {}
        for mode in ("plain","header","both"):
            rows = [row for item in results if item["split"]==split
                    for key,row in item["contexts"].items() if mode in (key,"both")]
            summary[split][mode] = {k:counts(rows,k) for k in ("exact_losses","digit_losses")}
    return summary


def check_training(records, training):
    """Reject reuse of an audit prompt, including inside a longer training prefix."""
    for row in training:
        x = row["x"]
        for r in records:
            probe = r["x"]
            if any(x[i:i+len(probe)]==probe for i in range(len(x)-len(probe)+1)):
                raise ValueError("audit prompt in training")


def run(root):
    path = root/"design.json"
    design = read(path)
    def traces(key):
        data = read(root/(key+".json"))
        if data["design"]!=sha(path) or data["checkpoint"]!=key:
            raise ValueError("source mismatch")
        return data["traces"]
    parent = traces(ORIGINAL)
    results = []
    overlap = {split:{True:set(),False:set()} for split in ("development","evaluation")}
    for key,item in design["models"].items():
        if key==ORIGINAL:
            continue
        folder = Path(item["path"]).parent
        training = read(folder/"training.json")
        check_training(design["records"],training["rows"])
        for row in training["rows"]:
            overlap[item["split"]][row["repair"]].add(tuple(row["x"]))
        ancestor = training["model"]
        if ancestor!=ORIGINAL and design["models"][ancestor]["split"]!=item["split"]:
            raise ValueError("shared edited ancestor across splits")
        results.append(dict(**item,checkpoint=key,ancestor=ancestor,training_rows=len(training["rows"]),
                            contexts=measure(design["records"],parent,traces(key))))
    summary = summarize(results)
    shared = {label:len(overlap["development"][kind] & overlap["evaluation"][kind])
              for kind,label in ((True,"repairs"),(False,"guards"))}
    if shared["repairs"]:
        raise ValueError("shared repair examples across splits")
    report = dict(design=sha(path),results=results,summary=summary,shared=shared)
    (root/"report.json").write_bytes(canonical(report))
    print(summary["evaluation"])


if __name__=="__main__":
    run(Path(sys.argv[1]))
