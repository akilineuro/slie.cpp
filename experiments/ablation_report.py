"""Paired behavior and interaction diagnostics. No threshold selection or promotion."""

import json
import sys
from array import array
from pathlib import Path
from statistics import fmean

from slie_cpp import Engine

from experiments.planner_ablation import MODEL, changes, read, sha

FACTORS = {"zero": [], "attn": ["attn"], "ffn": ["ffn"], "both": ["attn", "ffn"]}


def diagnostic(rows):
    """Inspect all four corners relative to a common precision control."""
    base, parent, zero, attention, ffn, both = (
        rows[k] for k in ("base", "A", *FACTORS)
    )
    groups = {
        key: [] for key in ("format", "attn", "ffn", "either", "joint", "rescued")
    }
    repaired = []
    retained = {k: [] for k in rows if k not in ("base", "A", "B")}
    interaction = []
    for i, (b, p, z, a, f, t) in enumerate(
        zip(base, parent, zero, attention, ffn, both, strict=True)
    ):
        if p["ok"] and not b["ok"]:
            repaired.append(i)
            for key, indices in retained.items():
                if rows[key][i]["ok"]:
                    indices.append(i)
        if z["ok"] != p["ok"]:
            groups["format"].append(i)
        if t["ok"] != z["ok"]:
            key = {
                (True, True): "either",
                (True, False): "attn",
                (False, True): "ffn",
                (False, False): "joint",
            }[a["ok"] == t["ok"], f["ok"] == t["ok"]]
            groups[key].append(i)
        elif a["ok"] != z["ok"] or f["ok"] != z["ok"]:
            groups["rescued"].append(i)
        if "nll" in z:
            interaction.append(t["nll"] - a["nll"] - f["nll"] + z["nll"])
    result = {"flips": groups, "parent_repairs": repaired, "retained": retained}
    if interaction:
        result["mean_abs_interaction_nats"] = fmean(map(abs, interaction))
    return result


def report(root, folder, arm):
    protocol = sha(root / "protocol.json")
    paths = {
        "base": MODEL,
        "A": root / (arm + "A") / "candidate.gguf",
        "B": root / (arm + "B") / "candidate.gguf",
    }
    hashes = {k: sha(path) for k, path in paths.items()}
    records = {}
    for k, label in (("base", "base"), ("A", arm + "A"), ("B", arm + "B")):
        old = read(root / (label + ".results.json"))
        if old["model"] != hashes[k] or old["protocol"] != protocol:
            raise ValueError("changed reference")
        records[k] = old["records"]
    roles = None
    for k, active in FACTORS.items():
        data = read(folder / (k + ".json"))
        if (
            data["active"] != active
            or data["protocol"] != protocol
            or data["lineage"] != hashes
            or (roles and roles != data["roles"])
        ):
            raise ValueError("mismatched ablation")
        roles = data["roles"]
        records[k] = data["records"]
    if records["B"] != records["both"] or data["model"] != hashes["B"]:
        raise ValueError("incorrect combined checkpoint")
    overlap = None
    for part in ("fresh", "shared"):
        k = part + "_ffn"
        data = read(folder.with_name(arm + "-split") / (k + ".json"))
        if (
            data["protocol"] != protocol
            or data["lineage"] != hashes
            or data["roles"] != roles
            or data["active"] != sorted([part, "ffn"])
            or not data["overlap"]
            or (overlap and overlap != data["overlap"])
        ):
            raise ValueError("inconsistent split")
        overlap = data["overlap"]
        records[k] = data["records"]
    key = roles["attn"]
    for stage in ("A", "B"):
        d = paths[stage].parent
        delta = array("f", (d / "edits" / (key + ".bin")).read_bytes())
        mask = read(d / "selection.json")["mask"][key]
        if (
            sorted(mask) != [i for i, v in enumerate(delta) if v]
            or len(mask) != read(d / "fit.json")["changed"][key]
        ):
            raise ValueError("selected and changed coordinates differ")
    types = {}
    for k, path in paths.items():
        with Engine(path, q8=True, concurrency=1) as e:
            tensors = e.model_layout().tensors
            types[k] = {name: tensors[name].dtype for name in roles.values()}
    vs = {
        ref: {k: changes(records[ref], r) for k, r in records.items()}
        for ref in ("base", "A", "zero")
    }
    details = {
        panel: diagnostic({k: v[panel] for k, v in records.items()})
        for panel in records["base"]
    }
    return {
        "protocol": protocol,
        "lineage": hashes,
        "types": types,
        "overlap": overlap,
        "vs": vs,
        "details": details,
    }


if __name__ == "__main__":
    root, dest = map(Path, sys.argv[1:])
    for arm in ("weighted", "ordinary"):
        result = report(root, dest / arm, arm)
        with (dest / (arm + ".report.json")).open("x") as f:
            json.dump(result, f, indent=2, allow_nan=False)
        print(arm, result["types"])
        for panel, d in result["details"].items():
            print(
                panel,
                [
                    result["vs"]["zero"][k][panel]["correct"]
                    for k in ("base", "A", *FACTORS, "fresh_ffn", "shared_ffn")
                ],
                d["flips"],
            )
