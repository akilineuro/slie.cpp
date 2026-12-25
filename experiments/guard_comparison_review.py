"""Offline comparison of matching planning rows, proposals and actual GGUFs."""
from collections import defaultdict
from pathlib import Path
import sys
from experiments.guard_comparison import setup, MODEL, BUILD, ORIGINAL, canonical, read, sha
from slie_cpp.sequence_targets import answer, pieces
from slie_cpp.evaluation.checkpoint import counts
from slie_cpp.projection_preview import responses
from slie_cpp.releases import open_release
from slie_cpp.step_rejection import summarize

PIN = "6bb00a631fcb3d14b8f161ca4e92ebf4f299a576bfe39b97facb9895414133fb"


def membership(rows, roots):
    groups = defaultdict(list)
    for j,row in enumerate(rows):
        if row.get("guard") != "profile":
            continue
        x = tuple(row["x"])
        (key,) = [key for key, prefix in roots.items() if x[:len(prefix)] == prefix]
        groups[key].append((x, row["target"], j))
    return groups


def match(risk, expanded, roots, expected, table):
    a, b = (membership(rows, roots) for rows in (risk, expanded))
    if not a or set(a) != set(b):
        raise ValueError("unmatched selected responses")
    result = []
    for key, records in b.items():
        prefix = roots[key]
        ids = []
        for x, token, _ in records:
            if x != prefix + tuple(ids):
                raise ValueError("broken protection chain")
            ids.append(token)
        if answer(ids, table, "line") != expected[key]:
            raise ValueError("incorrect protected answer")
        (anchor,) = a[key]
        (index,) = [i for x,t,i in records if (x,t) == anchor[:2]]
        result.append((anchor[2],index))
    return sorted(result)


def analyze(history, rows, indices):
    baseline = history[0]["margins"]
    repairs = [j for j,r in enumerate(rows) if r["repair"]]
    result = summarize(history, rows)
    steps = history[1:]
    result.update(
        best_weakest_repair_margin=max(min(s["margins"][j] for j in repairs) for s in steps),
        all_anchor_floors_kept=sum(all(s["margins"][j] >= baseline[j] for j in indices) for s in steps),
        profile_passes=sum(s["protection"]["profile"]["passed"] for s in steps),
        confidence_passes=sum(s["protection"]["confidence"]["passed"] for s in steps),
        native_checks=sum("native_preflight" in s for s in steps),
        selectable=sum(s["selectable"] for s in steps),
    )
    result["joint_proposals"] = []
    for step in steps:
        if not all(step["margins"][j] > 0 for j in repairs):
            continue
        lower = [j for j,r in enumerate(rows)
                 if r.get("guard") == "profile" and step["margins"][j] < baseline[j]]
        result["joint_proposals"].append(dict(
            step=step["step"], lower_profile_positions=len(lower),
            lower_anchor_positions=sum(j in indices for j in lower),
            winner_losses=sum(v["lost"] for v in step["protection"].values()),
            protected=step["eligible"],
        ))
    return result


def review_arms(root, protocol, pin):
    frozen = read(root/"design.json")
    spec,panel,_,cal,plain = protocol()
    if (sha(root/"design.json") != pin or sha(MODEL) != ORIGINAL
            or sha(root/"profile.npz") != frozen["profile"]
            or canonical(spec) != canonical({k:frozen[k] for k in spec})):
        raise ValueError("changed protocol")
    header = cal.encode(MODEL,BUILD)[1+len(plain):]
    roots = {(mode,i):p for mode,group in (("plain",plain),("cached",header))
             for i,p in enumerate(group)}
    expected = {key:spec["planning"][key[1]][2].encode() for key in roots}
    summary, rows, histories, masks = {}, {}, {}, {}
    for arm in frozen["arms"]:
        folder = root/arm
        with open_release(folder/"journal",scope="synthetic",artifacts={ORIGINAL:MODEL},
                          slots=4096,concurrency=1,q8=True) as pair:
            if pair.active_digest != ORIGINAL or pair.release_generation != 1:
                raise ValueError("unexpected deployment")
            actions = [r[0] for r in pair._journal.db.execute("SELECT action FROM history ORDER BY id")]
        worker = read(folder/"worker.json")
        meta = read(folder/"training.json")
        attempt = read(folder/"attempt.json")
        rows[arm] = meta["rows"]
        if (meta["model"] != ORIGINAL or meta["profile_sha256"] != frozen["profile"]
                or meta.get("cpu_fit",False) is not frozen.get("cpu_fit",False)
                or not all(meta[k] for k in ("align_native","restore_confidence","protect_rivals","window_id"))
                or meta["budget"] != frozen["budget"] or meta["factor_bytes"] != frozen["factor_bytes"]
                or len(rows[arm]) != attempt["count"] or attempt["coverage"] != worker["coverage"]
                or canonical(responses(rows[arm])) != canonical(frozen["repairs"]+frozen["replay"])):
            raise ValueError("unmatched worker settings")
        selection = read(folder/"selection.json")
        if (selection["model"] != ORIGINAL
                or [{k:v for k,v in r.items() if k != "winner"} for r in selection["rows"]] != rows[arm]
                or any(len(set(ids)) != frozen["budget"] or len(ids) != frozen["budget"]
                       for ids in selection["mask"].values())):
            raise ValueError("changed coordinate selection")
        masks[arm] = {(key,i) for key, ids in selection["mask"].items() for i in ids}
        report = summary[arm] = dict(actions=actions, status=worker["status"],
                                      projections=sorted(selection["mask"]),
                                      baseline=worker["readiness"]["panels"]["complete"]["original"])
        candidate = folder/"candidate.gguf"
        report["exported"] = candidate.exists()
        if candidate.exists():
            digest = (folder/"candidate.sha256").read_text().strip()
            if sha(candidate) != digest or digest == ORIGINAL:
                raise ValueError("bad export")
            measured = panel.measure(BUILD,(MODEL,ORIGINAL),(candidate,digest))
            panel.check_domain_evidence(measured)
            (folder/"restart.json").write_bytes(canonical(measured))
            report["complete"] = counts(measured["comparisons"])["original"]
            report["strict_assessment"] = measured["passed"] and all(
                groups[tag]["kept"] + groups[tag]["gains"] == groups[tag]["count"]
                for groups in report["complete"].values() for tag in ("repair","held_out")
            )
            histories[arm] = read(folder/"fit.json")["history"]
        else:
            if actions != ["initial","reject_step"]:
                raise ValueError("unexpected rejection")
            histories[arm] = read(folder/"steps.json")
    return summary, rows, histories, masks, roots, expected


def run(root):
    summary, rows, histories, masks, roots, expected = review_arms(root, setup, PIN)
    if summary["risk"]["baseline"] != summary["complete"]["baseline"]:
        raise ValueError("different parent behavior")
    table = pieces(MODEL, BUILD, {r["target"] for r in rows["complete"]})
    pairs = match(rows["risk"],rows["complete"],roots,expected,table)
    if len(pairs) != read(root/"sizing.json")["required"]:
        raise ValueError("incomplete coverage")
    for i,arm in enumerate(("risk","complete")):
        summary[arm]["profile_positions"] = sum(r.get("guard")=="profile" for r in rows[arm])
        summary[arm]["steps"] = analyze(histories[arm], rows[arm], [p[i] for p in pairs])
    summary["matched_responses"] = len(pairs)
    summary["common_coordinates"] = len(masks["risk"] & masks["complete"])
    if sha(MODEL) != ORIGINAL:
        raise ValueError("parent changed")
    (root/"summary.json").write_bytes(canonical(summary))
    print(summary)


if __name__ == "__main__":
    run(Path(sys.argv[1]))
