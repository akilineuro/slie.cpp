"""Verify an entire frozen comparison and attribute paired gains and losses."""

import sys
from pathlib import Path

import numpy as np

from experiments.ancestor_report import verify_results
from experiments.guard_coverage_trial import save
from experiments.interference_capture import PIN
from experiments.revision_capture import ARMS, ROOT, planning, read, sha


def compare(parent, proposal, candidate):
    if not parent or not len(parent) == len(proposal) == len(candidate):
        raise ValueError("incomplete decisions")
    rows = list(zip(parent, proposal, candidate, strict=True))
    if any(type(value) is not bool for row in rows for value in row):
        raise ValueError("invalid decisions")
    return {
        "total": len(rows),
        "parent": sum(parent),
        "proposal": sum(proposal),
        "correct": sum(candidate),
        "gains": sum(not p and c for p, _, c in rows),
        "losses": sum(p and not c for p, _, c in rows),
        "retained_gains": sum(not p and q and c for p, q, c in rows),
        "dropped_gains": sum(not p and q and not c for p, q, c in rows),
        "recovered": sum(p and not q and c for p, q, c in rows),
        "new_losses": sum(p and q and not c for p, q, c in rows),
    }


def continuation_counts(data, records):
    """Describe strict failures without changing their grades."""
    counts = {
        "exact": 0,
        "punctuation": 0,
        "extra_text": 0,
        "other": 0,
        "wrong_first": 0,
    }
    for group, rows in records.items():
        for row, (_, answer) in zip(rows, data["cases"][group], strict=True):
            line = (
                bytes.fromhex(row["bytes"])
                .partition(b"\n")[0]
                .decode(errors="replace")
                .strip()
            )
            target = answer.strip()
            if row["line"]:
                kind = "exact"
            elif not row["first"]:
                kind = "wrong_first"
            elif line.startswith(target) and line[len(target) :].strip() in (
                ".",
                "!",
                "?",
                ",",
            ):
                kind = "punctuation"
            elif line.startswith(target) and line[len(target) :].strip():
                kind = "extra_text"
            else:
                kind = "other"
            counts[kind] += 1
    return counts


def scores(data, records, arm, label, baseline):
    result = {}
    for group in ("all", "unseen", *data["cases"]):
        groups = (
            list(data["cases"])
            if group == "all"
            else (
                [k for k in data["cases"] if not k.endswith("_train")]
                if group == "unseen"
                else [group]
            )
        )
        result[group] = {}
        for metric in ("first", "line"):
            result[group][metric] = compare(
                *[
                    [item[metric] for k in groups for item in records[name][k]]
                    for name in (baseline, arm, label)
                ]
            )
    return result


def validate_edit(out, arm, manifest):
    folder = ROOT / arm
    masks = read(folder / "selection.json")["mask"]
    source = out / (arm + ".npz")
    with np.load(source, allow_pickle=False) as archive:
        if str(archive["selection"]) != sha(folder / "selection.json"):
            raise ValueError("changed selection")
        proposal = archive["proposal"].astype(float)
    norms = {}
    for kind in ("revised", "scaled"):
        label = arm + "-" + kind
        fields = manifest[label]
        path = out / label / "edits"
        if {p.name for p in path.iterdir()} != {k + ".bin" for k in masks} or fields[
            "constraints"
        ] != sha(source):
            raise ValueError("changed edit files")
        parts = []
        for key, indices in masks.items():
            words = np.fromfile(path / (key + ".bin"), "<f4")
            if words.nbytes != (
                folder / "edits" / (key + ".bin")
            ).stat().st_size or not set(np.flatnonzero(words)) <= set(indices):
                raise ValueError("outside edit mask")
            parts.append(words[indices])
        edit = np.concatenate(parts).astype(float)
        norms[kind] = float(np.linalg.norm(edit))
        if (
            len(edit) != fields["coordinates"]
            or not 0 < norms[kind] <= np.linalg.norm(proposal)
            or not np.isclose(norms[kind], fields["norm"], rtol=1e-12, atol=0)
        ):
            raise ValueError("invalid edit size")
        if kind == "scaled":
            target = (proposal * fields["revision"]["norm_fraction"]).astype("<f4")
            np.testing.assert_array_equal(target, edit)
    if not np.isclose(norms["scaled"], norms["revised"], rtol=1e-6, atol=0):
        raise ValueError("unequal control norm")


def native_clearance(out, arm, label):
    """Recheck the actual FP32 scores after export, including unmodeled rivals."""
    parent = np.load(out / "A.npy", allow_pickle=False).astype(float)
    candidate = np.load(out / (label + ".npy"), allow_pickle=False).astype(float)
    winners = parent.argmax(axis=1)
    positions = np.arange(len(winners))
    old = parent[positions, winners, None] - parent
    new = candidate[positions, winners, None] - candidate
    with np.load(out / (arm + ".npz"), allow_pickle=False) as data:
        pos, target, rival = data["pairs"].T
        np.testing.assert_array_equal(target, winners[pos])
        np.testing.assert_array_equal(data["old"], old[pos, rival])
        if arm == label:
            np.testing.assert_array_equal(data["new"], new[pos, rival])
    clearance = new - old / 2
    clearance[positions, winners] = np.inf
    violated = clearance < 0
    modeled = int(violated[pos, rival].sum())
    return {
        "modeled_pairs": len(pos),
        "violated_pairs": modeled,
        "other_violated_pairs": int(violated.sum()) - modeled,
        "worst_clearance": float(clearance.min()),
    }


def report(out, pin):
    models, clean, check = planning()
    if sha(out / "frozen.json") != pin or sha(ROOT / "protocol.json") != PIN:
        raise ValueError("changed protocol")
    manifest = read(out / "frozen.json")
    if set(manifest) != {a + "-" + k for a in ARMS for k in ("revised", "scaled")}:
        raise ValueError("missing model")
    data = read(ROOT / "protocol.json")
    for arm in ARMS:
        validate_edit(out, arm, manifest)
    for name, row in manifest.items():
        if (
            row["parent"] != models["A"]
            or row["proposal"] != models[name.split("-")[0]]
        ):
            raise ValueError("unexpected origin")
        models[name] = row["model"]
    modes = {}
    for mode in data["modes"]:
        modes[mode] = {}
        for name, digest in models.items():
            path = (out if name in manifest else ROOT) / f"{name}.{mode}.json"
            modes[mode][name] = verify_results(data, read(path), mode, PIN, digest)
    if modes["cached"] != modes["header"]:
        raise ValueError("generation cache discrepancy")
    summary = {}

    def planning_winners(name):
        meta = read(out / (name + ".json"))
        path = out / (name + ".npy")
        if meta["model"] != models[name] or meta["capture"] != sha(path):
            raise ValueError("invalid capture")
        values = np.load(path, allow_pickle=False)
        if values.shape != (len(clean), 151936) or not np.isfinite(values).all():
            raise ValueError("invalid scores")
        return values.argmax(axis=1)

    original = planning_winners("A")
    for name in (*ARMS, *manifest):
        check()
        arm = name.split("-")[0]
        audit = read(out / (name + ".audit.json"))
        calibration = audit["calibration"]
        changed = np.flatnonzero(original != planning_winners(name)).tolist()
        if (
            audit["frozen"] != pin
            or changed != audit["planning"]
            or calibration["count"] != 40
            or calibration["models"]
            != {
                "original": models["base"],
                "parent": models["A"],
                "candidate": models[name],
            }
            or calibration["cache_mismatches"]
            != {"original": 0, "parent": 0, "candidate": 0}
            or set(calibration["changed"]) != {"original", "parent"}
        ):
            raise ValueError("invalid calibration audit")
        for counts in calibration["changed"].values():
            if (
                set(counts) != set(modes)
                or counts["cached"] != counts["header"]
                or any(type(n) is not int or not 0 <= n <= 40 for n in counts.values())
            ):
                raise ValueError("incomplete calibration")
        if calibration["passed"] is not (
            not any(any(v.values()) for v in calibration["changed"].values())
        ):
            raise ValueError("inconsistent calibration verdict")
        summary[name] = {
            "audit": audit,
            "vs": {},
            "native_clearance": native_clearance(out, arm, name),
        }
        summary[name]["continuations"] = {
            mode: continuation_counts(data, records[name])
            for mode, records in modes.items()
        }
        for baseline in ("A", "base"):
            summary[name]["vs"][baseline] = {
                mode: scores(data, records, arm, name, baseline)
                for mode, records in modes.items()
            }
        print(name, changed, calibration["changed"], flush=True)
        for mode in ("plain", "cached"):
            s = summary[name]["vs"]["A"][mode]
            print(
                mode,
                s["all"]["first"],
                "unseen",
                s["unseen"]["first"]["correct"],
                "line",
                s["all"]["line"]["correct"],
            )
    return summary


if __name__ == "__main__":
    out = Path(sys.argv[1])
    save(out / "summary.json", report(out, sys.argv[2]))
