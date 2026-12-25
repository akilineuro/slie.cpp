"""Fresh-process verification of the offline confidence trial. No fitting."""
from dataclasses import replace
from pathlib import Path
import sys

from experiments.paired_worker_review import check_rows, read, rejection
from experiments.restore_worker import BUILD, MODEL, ORIGINAL, canonical, examples, prepare_panel, sha
from slie_cpp.evaluation.checkpoint import counts
from slie_cpp.releases import open_release

PIN = "31e77caafdd71193756cb674c811a38424fe0002dfc23370268e80a5aac1f654"


def check_pair(ordinary, restored):
    if ordinary[0] != restored[0]:
        raise ValueError("different parent")
    if {k:v for k,v in restored[1].items() if k != "restoration"} != ordinary[1]:
        raise ValueError("different first proposal")
    correction = restored[1].get("restoration")
    if correction and correction["applied"]:
        if (len(restored) < 3 or not 0 <= correction["norm_ratio"] <= 1
                or not 0 < correction["change_fraction"] <= 0.25):
            raise ValueError("invalid restoration bounds")


def audit(root):
    if sha(root / "design.json") != PIN or sha(MODEL) != ORIGINAL:
        raise ValueError("changed model or design")
    frozen = read(root / "design.json")
    protocol = read(root / "protocol.json")
    if any(frozen[k] != v for k,v in protocol.items()):
        raise ValueError("protocol changed")
    design, panel, _, _, bank, policy, _ = prepare_panel(*examples(), single=False)
    policy = replace(policy, paired_contexts=True)
    if policy.input_id() != frozen["policy"] or any(
        canonical(design[k]) != canonical(frozen[k]) for k in
        ("groups","profile","model","calibration","manifest","budget","guards")
    ):
        raise ValueError("assessment changed")
    header = policy.calibration.encode(MODEL,BUILD)[1 + len(bank.prefixes):]
    summary = {}
    for arm in frozen["arms"]:
        folder = root / arm
        worker = read(folder / "worker.json")
        with open_release(folder/"journal", scope="synthetic", artifacts={ORIGINAL: MODEL},
                          slots=4096, concurrency=1, q8=True) as pair:
            if pair.active_digest != ORIGINAL or pair.release_generation != 1:
                raise ValueError("unexpected activation")
            actions = [r[0] for r in pair._journal.db.execute("SELECT action FROM history ORDER BY id")]
        result = dict(status=worker["status"], actions=actions, original_active=True)
        summary[arm] = result
        meta = read(folder/"training.json")
        if meta["restore_confidence"] is not (arm=="restore"):
            raise ValueError("wrong correction policy")
        result["guards"] = check_rows(frozen, meta, "paired", bank.prefixes, header)
        selection = read(folder/"selection.json")
        if selection["model"] != ORIGINAL or not selection["mask"]:
            raise ValueError("missing weight selection")
        result["mask"] = {k:len(v) for k,v in selection["mask"].items()}
        result["selection_digest"] = sha(folder/"selection.json")
        if arm=="ordinary":
            first = meta
            masks = selection["mask"]
        elif masks != selection["mask"]:
            raise ValueError("different selected coordinates")
        elif {**first, "restore_confidence": True} != meta:
            raise ValueError("unmatched fit inputs")
        candidate = folder/"candidate.gguf"
        if not candidate.exists():
            if actions != ["initial","reject_step"]:
                raise ValueError("missing candidate")
            history = read(folder/"rejection.json")
            result["rejected"] = rejection(history)
        else:
            history = read(folder/"fit.json")["history"]
            digest = (folder/"candidate.sha256").read_text().strip()
            if sha(candidate) != digest:
                raise ValueError("changed candidate")
            measured = panel.measure(BUILD,(MODEL,ORIGINAL),(candidate,digest))
            panel.check_domain_evidence(measured)
            result["complete"] = counts(measured["comparisons"])["original"]
            result["transfer"] = {
                mode: [sum(after for (_, after), (_, key) in zip(
                    groups["held_out"][i:i+4], frozen["transfer"][i:i+4], strict=True
                ) if key == label) for i in (0,4) for label in (" < right", " > right")]
                for mode, groups in measured["comparisons"]["original"].items()
            }
            result["balanced"] = all(n > 0 for mode in result["transfer"].values() for n in mode)
            result["assessment"] = measured["passed"]
            (folder/"restart.json").write_bytes(canonical(measured))
        result["steps"] = [{k:v for k,v in row.items()
                            if k in ("step","loss","eligible","protection","restoration")}
                           for row in history[:3]]
    check_pair(summary["ordinary"]["steps"], summary["restore"]["steps"])
    if sha(MODEL) != ORIGINAL:
        raise ValueError("changed original")
    with (root/"summary.json").open("xb") as file:
        file.write(canonical(summary))
    for name, value in summary.items():
        print(name, value["status"], value["actions"], value["steps"][1].get("restoration"))


if __name__ == "__main__":
    audit(Path(sys.argv[1]))
