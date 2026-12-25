"""Fresh-process audit of the two frozen context policies. Cannot fit or activate."""
from pathlib import Path
import sys

from experiments.context_guards import BUILD, MODEL, ORIGINAL, canonical, sha, setup
from experiments.paired_worker_review import check_rows, read, rejection
from slie_cpp.evaluation.checkpoint import counts
from slie_cpp.releases import open_release

PIN = "e91fd3f9ceba382e5624d235a6d2502e02239ff99a0f09fb9bd52f3dc8861634"


def contrasts(rows, tasks):
    if len(rows) != 8 or len(tasks) != len(rows):
        raise ValueError("incomplete transfer evidence")
    result = {}
    for start, name in ((0,"names"), (4,"wording")):
        labels = [key for _,key in tasks[start:start+4]]
        if sorted(labels) != [" & b"]*2 + [" | b"]*2:
            raise ValueError("unbalanced task")
        group = rows[start:start+4]
        result[name] = {label: sum(b for (_,b), key in zip(group,labels,strict=True) if key==label)
                        for label in sorted(set(labels))}
    return result


def check_extension(base, extra, grades):
    prior = [set(v) for v in base]
    if len(prior) != 2 or prior[0] != prior[1] or not prior[0] or len(extra) != 2:
        raise ValueError("missing matched pair")
    for i,(a,b) in enumerate(zip(grades["plain"], grades["cached"], strict=True)):
        if i in prior[0] and (a,b) != ("kept","kept"):
            raise ValueError("unverified pair")
        if (a,b) == ("kept","both_incorrect"):
            prior[0].add(i)
        if (a,b) == ("both_incorrect","kept"):
            prior[1].add(i)
    if any(sorted(indices) != observed for indices,observed in zip(prior,extra,strict=True)):
        raise ValueError("incorrect single-context selection")


def audit(root):
    if sha(root/"design.json") != PIN:
        raise ValueError("changed experiment")
    design, panel, policies, _ = setup(root)
    if canonical(design) != (root/"design.json").read_bytes():
        raise ValueError("changed policy or grade preflight")
    rule = policies["extended"]
    encoded = rule._encode(MODEL, BUILD)
    header = encoded[1+len(rule.bank.prefixes):]
    grades, _ = rule._grade(MODEL, encoded, lambda: True)
    result = {}
    paired_rows = set()
    for name, policy in policies.items():
        folder = root / name
        worker = read(folder/"worker.json")
        with open_release(folder/"journal",scope="synthetic",artifacts={ORIGINAL:MODEL},
                          slots=4096,concurrency=1,q8=True) as pair:
            if pair.active_digest != ORIGINAL or pair.release_generation != 1:
                raise ValueError("unexpected activation")
            actions = [r[0] for r in pair._journal.db.execute("SELECT action FROM history ORDER BY id")]
        current = dict(status=worker["status"], actions=actions, original_active=True)
        result[name] = current
        meta = read(folder/"training.json")
        if meta["restore_confidence"] is not True or meta["edit_radius"] is not None:
            raise ValueError("wrong solver")
        current["selected"] = check_rows({**design,"guard_rows":policy.bank.limit}, meta,
            "paired" if name=="pairs" else "extended", policy.bank.prefixes, header)
        profile = {canonical(row) for row in meta["rows"] if row.get("guard")=="profile"}
        if name=="pairs":
            paired_rows = profile
        else:
            check_extension(result["pairs"]["selected"],current["selected"],grades)
            if not paired_rows < profile:
                raise ValueError("paired guard targets or positions changed")
        selection = read(folder/"selection.json")
        if selection["model"] != ORIGINAL or not selection["mask"]:
            raise ValueError("selection mismatch")
        current["mask"] = {k:len(v) for k,v in selection["mask"].items()}
        candidate = folder/"candidate.gguf"
        if not candidate.exists():
            if actions != ["initial","reject_step"]:
                raise ValueError("missing artifact")
            history = read(folder/"rejection.json")
            current["rejection"] = rejection(history)
        else:
            fit = read(folder/"fit.json")
            history = fit["history"]
            current["best"] = fit["best_step"]
            digest = (folder/"candidate.sha256").read_text().strip()
            if sha(candidate) != digest:
                raise ValueError("candidate drift")
            measured = panel.measure(BUILD,(MODEL,ORIGINAL),(candidate,digest))
            panel.check_domain_evidence(measured)
            current["complete"] = counts(measured["comparisons"])["original"]
            current["assessment"] = measured["passed"]
            current["contrasts"] = {mode:contrasts(groups["held_out"],design["groups"]["held_out"])
                for mode,groups in measured["comparisons"]["original"].items()}
            current["balanced"] = all(n > 0 for groups in current["contrasts"].values()
                                      for labels in groups.values() for n in labels.values())
            after, _ = rule._grade(candidate, rule._encode(candidate, BUILD), lambda: True)
            current["lost"] = {mode:[i for i,(a,b) in enumerate(zip(grades[mode],after[mode],strict=True))
                                      if a=="kept" and b!="kept"] for mode in grades}
            if sha(candidate) != digest:
                raise ValueError("artifact changed")
            with (folder/"restart.json").open("xb") as f:
                f.write(canonical(measured))
        current["steps"] = [{k:v for k,v in h.items() if k!="margins"} for h in history[:3]]
        print(name,current["status"],current.get("complete"),current.get("lost"),flush=True)
    if sha(MODEL) != ORIGINAL:
        raise ValueError("parent drift")
    with (root/"summary.json").open("xb") as f:
        f.write(canonical(result))


if __name__ == "__main__":
    audit(Path(sys.argv[1]))
