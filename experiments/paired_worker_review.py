"""Audit an already finished synthetic paired-worker run. Never calls fit."""
import json
from pathlib import Path
import sys

from experiments.paired_worker import ARMS, BUILD, MODEL, ORIGINAL, canonical, setup, sha
from experiments.routing_restart import transfer
from slie_cpp.evaluation.checkpoint import counts
from slie_cpp.releases import open_release

PIN = "8a6ebd3ffe972b53b3f7911fcc1f1088b66182eee914bb54d4de8a0ed0f848e8"


def read(path):
    return json.loads(path.read_bytes())


def check_rows(design, meta, arm, plain, header):
    expected = sorted((tuple(x), y[0], flag)
                      for name, flag in (("repairs", True), ("replay", False))
                      for x,y in design[name])
    actual = sorted((tuple(r["x"]), r["target"], r["repair"])
                    for r in meta["rows"] if r.get("guard") != "profile")
    if (actual != expected or meta["model"] != design["model"]
            or meta["budget"] != design["budget"] or meta["profile_sha256"] != design["profile"]
            or meta["factor_bytes"] != design["factor_bytes"] or not meta["protect_rivals"]):
        raise ValueError("mismatched training inputs")
    selected = set()
    for row in meta["rows"]:
        if row.get("guard") != "profile":
            continue
        x = tuple(row["x"])
        matches = [(mode,i) for mode,bank in enumerate((plain,header))
                   for i,p in enumerate(bank) if x[:len(p)] == p and len(x)-len(p) < 4]
        if len(matches) != 1 or matches[0] in selected or row["repair"]:
            raise ValueError("unbound planning row")
        selected.add(matches[0])
    if len(selected) != design["guard_rows"]:
        raise ValueError("wrong planning budget")
    prompts = [{i for mode,i in selected if mode == m} for m in (0,1)]
    if (arm == "plain" and prompts[1]) or (arm == "paired" and prompts[0] != prompts[1]):
        raise ValueError("wrong planning contexts")
    return [sorted(group) for group in prompts]


def rejection(history):
    if not 1 <= len(history) <= 9 or any(h["step"] != i for i,h in enumerate(history)):
        raise ValueError("incomplete rejection history")
    improving = [h for h in history[1:] if h["loss"] < history[0]["loss"]]
    if any(h["eligible"] for h in improving):
        raise ValueError("eligible improvement omitted")
    return dict(steps=len(history), improving=len(improving),
                failed_votes={group: sum(not h["protection"][group]["passed"] for h in improving)
                              for group in history[0]["protection"]},
                lost_winner_steps={group: sum(h["protection"][group]["lost"] > 0 for h in improving)
                                   for group in history[0]["protection"]})


def evaluate(root):
    if sha(root/"design.json") != PIN:
        raise ValueError("changed design")
    frozen = read(root/"design.json")
    design, panel, _, _, bank, policies, _ = setup()
    if (canonical(design) != (root/"protocol.json").read_bytes()
            or any(canonical(v) != canonical(frozen[k]) for k,v in design.items())):
        raise ValueError("changed protocol")
    enc = policies["plain"].calibration.encode(MODEL,BUILD)
    header = enc[1+len(bank.prefixes):]
    results = {}
    for arm in ARMS:
        folder = root/arm
        worker = read(folder/"worker.json")
        with open_release(folder/"journal", scope="synthetic", artifacts={ORIGINAL: MODEL},
                          slots=4096, concurrency=1, q8=True) as pair:
            if pair.active_digest != ORIGINAL or pair.release_generation != 1:
                raise ValueError("unexpected activation")
            actions = [r[0] for r in pair._journal.db.execute("SELECT action FROM history ORDER BY id")]
        result = dict(status=worker["status"], history=actions, original_active=True)
        results[arm] = result
        if not (folder/"training.json").exists():
            if worker["readiness"]["passed"] and worker["coverage"]["passed"]:
                raise ValueError("missing fit record")
            continue
        meta = read(folder/"training.json")
        result["guard_indices"] = check_rows(frozen, meta, arm, bank.prefixes, header)
        candidate = folder/"candidate.gguf"
        if not candidate.exists():
            if actions != ["initial", "reject_step"]:
                raise ValueError("missing exported checkpoint")
            result["rejection"] = rejection(read(folder/"rejection.json"))
            continue
        digest = (folder/"candidate.sha256").read_text().strip()
        if sha(candidate) != digest:
            raise ValueError("changed candidate")
        measured = panel.measure(BUILD,(MODEL,ORIGINAL),(candidate,digest))
        panel.check_domain_evidence(measured)
        labels = [a for _,a in frozen["groups"]["held_out"]]
        by_mode = {mode: transfer(groups["held_out"],labels)
                   for mode,groups in measured["comparisons"]["original"].items()}
        result.update(assessment=measured["passed"], transfer=by_mode,
                      balanced=all(n>0 for mode in by_mode.values() for s in mode.values() for n in s.values()),
                      complete=counts(measured["comparisons"])["original"],
                      first=counts(measured["first_token"])["original"])
        with (folder/"restart.json").open("xb") as f:
            f.write(canonical(measured))
    if sha(MODEL) != ORIGINAL:
        raise ValueError("changed parent")
    with (root/"summary.json").open("xb") as f:
        f.write(canonical(results))
    print(results)


if __name__ == "__main__":
    evaluate(Path(sys.argv[1]))
