"""Offline CPU activation precision comparison on the frozen 40-case panel."""

import sys
import tempfile
from pathlib import Path

from experiments.window_evaluation import banks, capture, grade, sha_bytes
from experiments.window_revision import (
    FOLDERS,
    MODEL,
    export,
    planning,
    read,
    save,
    sha,
)

ARCHIVE = Path("runs/window-revision-04")
PROTOCOL = "4ef31edbf508612d326232460b674a1e7b33a4c770aeb6834db96755ccce48d7"
KINDS = ("raw", "scaled", "projected")


def run(out):
    baseline_dir = ARCHIVE / "evaluation"
    if not __debug__ or sha(baseline_dir / "protocol.json") != PROTOCOL:
        raise ValueError("unverified assessment")
    protocol = read(baseline_dir / "protocol.json")
    if sha(ARCHIVE / "frozen.json") != protocol["frozen"]:
        raise ValueError("changed frozen manifest")
    manifest = read(ARCHIVE / "frozen.json")
    plan, check, models = planning()
    bank, encoded, panel = banks(plan)
    if (
        manifest["parent"] != models["A"]
        or manifest["planning"] != plan.input_id()
        or protocol
        != {
            "frozen": protocol["frozen"],
            "planning": plan.input_id(),
            "calibration": bank.input_id(encoded),
            "assessment": sha_bytes(panel.manifest),
            "batch": 16,
        }
        or set(manifest["arms"]) != set(FOLDERS)
        or len(bank.prompts) % 16
    ):
        raise ValueError("changed sources or batch boundaries")
    out.mkdir(parents=True, exist_ok=True)

    def evaluate(name, path, digest):
        expected = read(baseline_dir / f"{name}.json")
        if name != "original":
            if expected["model"] != digest:
                raise ValueError("wrong archived score identity")
            expected = expected["scores"]
        result = {"model": digest, "protocol": PROTOCOL}
        for mode in ("q8", "float"):
            streams = capture(
                path,
                digest,
                bank,
                encoded,
                panel,
                check,
                q8=mode == "q8",
                coding_only=True,
            )
            result[mode] = grade(streams, bank, panel, coding_only=True)
            if mode == "q8" and result[mode] != expected:
                raise ValueError(f"archived grades disagree for {name}")
            result[mode + "_tokens"] = {
                tag: [[e[0] for e in events] for events in stream]
                for tag, stream in streams.items()
            }
            print(
                name,
                mode,
                "complete",
                [
                    sum(map(sum, groups.values()))
                    for groups in result[mode]["complete"].values()
                ],
                flush=True,
            )
        save(out / f"{name}.json", result)

    evaluate("original", MODEL, models["A"])
    for arm, folder in FOLDERS.items():
        spec = manifest["arms"][arm]
        if spec["raw"] != models[arm] or sha(folder / "selection.json") != spec["mask"]:
            raise ValueError("changed archive")
        for kind in KINDS:
            with tempfile.TemporaryDirectory(dir=out) as tmp:
                path = folder / "candidate.gguf"
                digest = spec["raw"]
                if kind != "raw":
                    path = Path(tmp) / "edit.gguf"
                    digest = spec[kind]["model"]
                    if export(ARCHIVE / arm / kind / "edits", path) != digest:
                        raise ValueError("changed export")
                evaluate(f"{arm}-{kind}", path, digest)
    if sha(MODEL) != models["A"]:
        raise ValueError("original changed")


if __name__ == "__main__":
    run(Path(sys.argv[1]))
