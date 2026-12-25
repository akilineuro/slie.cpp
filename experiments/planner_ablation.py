"""Replay a saved two-family update with controlled matrix precision, offline."""

import json
import math
import re
import shutil
import subprocess
import sys
import tempfile
from array import array
from pathlib import Path

from experiments.planner_eval import BUILD, MODEL, changes, evaluate, sha


def read(path):
    return json.loads(path.read_text())


def families(names):
    result = {}
    for name in names:
        match = re.fullmatch(r"blk\.\d+\.(attn|ffn)_\w+\.weight", name)
        if not match or match[1] in result:
            raise ValueError("expected one matrix per family")
        result[match[1]] = name
    if set(result) != {"attn", "ffn"}:
        raise ValueError("incomplete edit")
    return result


def partition(delta, previous, current):
    """Separate prior-mask reuse without fitting or rescaling either part."""

    def checked(mask):
        if any(type(i) is not int or not 0 <= i < len(delta) for i in mask) or len(
            set(mask)
        ) != len(mask):
            raise ValueError("invalid mask")
        return set(mask)

    old, selected = checked(previous), checked(current)
    overlap = old & selected
    if not overlap or overlap == selected:
        raise ValueError("need both shared and new positions")
    shared = array("f", [0]) * len(delta)
    fresh = array("f", delta)
    for i, x in enumerate(delta):
        if not math.isfinite(x) or (x and i not in selected):
            raise ValueError("invalid edit")
        if i in overlap:
            shared[i] = x
            fresh[i] = 0
    energy = sum(x * x for x in delta)
    reused = sum(x * x for x in shared)
    if not 0 < reused < energy:
        raise ValueError("degenerate split")
    return {"shared": shared, "fresh": fresh}, {
        "count": len(overlap),
        "total": len(selected),
        "energy_share": reused / energy,
    }


def merge(parent, folder, dest, roles, active, parts=None):
    edits = dest.parent / "edits"
    edits.mkdir()
    for role, name in roles.items():
        source = folder / "edits" / (name + ".bin")
        target = edits / source.name
        if role == "attn" and parts is not None:
            with target.open("xb") as f:
                parts.tofile(f)
        elif role in active:
            shutil.copyfile(source, target)
        else:
            with target.open("xb") as f:
                f.truncate(source.stat().st_size)
    digest = subprocess.check_output(
        [BUILD / "slie-attention-weights", parent, edits, dest, "--internal"], text=True
    ).strip()
    if sha(dest) != digest:
        raise ValueError("invalid reconstruction")
    return digest


def run(root, out, arm, split=False):
    if arm not in ("weighted", "ordinary"):
        raise ValueError("invalid arm")
    out.mkdir()
    protocol = root / "protocol.json"
    config = read(protocol)
    fingerprint = sha(protocol)
    parent = root / (arm + "A") / "candidate.gguf"
    folder = root / (arm + "B")
    child = folder / "candidate.gguf"
    paths = {"base": MODEL, "A": parent, "B": child}
    labels = {"base": "base", "A": arm + "A", "B": arm + "B"}
    archived = {
        k: read(root / (label + ".results.json")) for k, label in labels.items()
    }
    hashes = {k: sha(path) for k, path in paths.items()}
    if hashes["base"] != config["model"]:
        raise ValueError("changed original")
    for key, data in archived.items():
        if data["model"] != hashes[key] or data["protocol"] != fingerprint:
            raise ValueError("changed archive")
    for key, prior in (("A", "base"), ("B", "A")):
        d = paths[key].parent
        if (
            read(d / "training.json")["model"] != hashes[prior]
            or (d / "candidate.sha256").read_text().strip() != hashes[key]
        ):
            raise ValueError("invalid lineage")
    selection = read(folder / "selection.json")
    roles = families(selection["mask"])
    if selection["model"] != hashes["A"] or {
        p.stem for p in (folder / "edits").glob("*.bin")
    } != set(roles.values()):
        raise ValueError("inconsistent selection")
    cases = (
        ("both", set(roles)),
        ("zero", set()),
        ("attn", {"attn"}),
        ("ffn", {"ffn"}),
    )
    parts = stats = None
    if split:
        key = roles["attn"]
        prior = read(parent.parent / "selection.json")
        if prior["model"] != hashes["base"]:
            raise ValueError("invalid mask parent")
        delta = array("f", (folder / "edits" / (key + ".bin")).read_bytes())
        parts, stats = partition(delta, prior["mask"][key], selection["mask"][key])
        for checkpoint in (parent.parent, folder):
            with tempfile.TemporaryDirectory(dir=out) as tmp:
                original = checkpoint == parent.parent
                base = MODEL if original else parent
                current = families(read(checkpoint / "selection.json")["mask"])
                actual = merge(
                    base, checkpoint, Path(tmp) / "replay.gguf", current, set(current)
                )
                if actual != hashes["A" if original else "B"]:
                    raise ValueError("inconsistent edit archive")
        cases = [("fresh_ffn", {"fresh", "ffn"}), ("shared_ffn", {"shared", "ffn"})]
    for name, active in cases:
        with tempfile.TemporaryDirectory(dir=out) as tmp:
            path = Path(tmp) / "candidate.gguf"
            digest = merge(
                parent,
                folder,
                path,
                roles,
                active,
                parts[name.split("_")[0]] if parts else None,
            )
            if name == "both" and digest != hashes["B"]:
                raise ValueError("combined reconstruction differs")
            print(arm, name, digest, flush=True)
            records = evaluate(path, config)
            if sha(path) != digest or sha(protocol) != fingerprint:
                raise ValueError("changed experiment")
            if name == "both" and records != archived["B"]["records"]:
                raise ValueError("combined predictions differ")
            result = {
                "model": digest,
                "protocol": fingerprint,
                "lineage": hashes,
                "roles": roles,
                "active": sorted(active),
                "overlap": stats,
                "records": records,
            }
            for key in ("base", "A"):
                result["vs_" + key] = changes(archived[key]["records"], records)
            with (out / (name + ".json")).open("x") as f:
                json.dump(result, f, indent=2, allow_nan=False)
            print(
                name, {k: v["correct"] for k, v in result["vs_A"].items()}, flush=True
            )
    if any(sha(path) != hashes[k] for k, path in paths.items()):
        raise ValueError("archive changed")


if __name__ == "__main__":
    if sys.argv[4:] not in ([], ["--split"]):
        raise ValueError("unknown ablation")
    run(Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3], bool(sys.argv[4:]))
