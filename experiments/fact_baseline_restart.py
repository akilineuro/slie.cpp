"""Fresh-process frozen assessment of an offline checkpoint. No worker calls."""

import json
import sys
from pathlib import Path

from slie_cpp.evaluation.checkpoint import canonical
from slie_cpp.evaluation.engine import sha
from slie_cpp.releases import open_release

from experiments.ancestor_trial import tokenize
from experiments.fact_baseline import BUILD, MODEL, ORIGINAL, design

PIN = "948979d63f791a151840f7ff8dd68a81f05aaff93dcd5d56c4cbcd83d94edc7f"


def group(rows, keys):
    if (
        len(rows) != len(keys)
        or not rows
        or any(type(x) is not bool for pair in rows for x in pair)
    ):
        raise ValueError("bad paired results")
    return {
        "size": len(rows),
        "before": sum(a for a, b in rows),
        "after": sum(b for a, b in rows),
        "gains": [k for k, (a, b) in zip(keys, rows, strict=True) if b and not a],
        "losses": [k for k, (a, b) in zip(keys, rows, strict=True) if a and not b],
    }


def summarize(spec, measured, extended):
    result = {}
    answers = spec["wording"] + spec["combinations"]
    keys = [p for p, _ in answers]
    retain = (
        [p for _, p, _ in spec["broad"]]
        if extended
        else [p for p, _ in spec["retention"]]
    )
    for level in ("first_token", "comparisons"):
        if measured[level]["original"] != measured[level]["parent"]:
            raise ValueError("reference mismatch")
        result[level] = {}
        for mode in ("plain", "catalog"):
            rows = measured[level]["original"][mode]
            if len(rows["repair"]) != 3 or len(rows["held_out"]) != len(keys):
                raise ValueError("panel size changed")
            n = len(spec["wording"])
            result[level][mode] = {
                "facts": group(
                    rows["repair"][:2], [p for p, _ in spec["training"][:2]]
                ),
                "replay": group(rows["repair"][2:], ["zero"]),
                "retention": group(rows["retention"], retain),
                "wording": group(rows["held_out"][:n], keys[:n]),
                "combinations": group(rows["held_out"][n:], keys[n:]),
            }
    return result


def run(root):
    def read(name):
        return json.loads((root / name).read_text())

    if sha(root / "design.json") != PIN:
        raise ValueError("unexpected design")
    spec, panel, extra, *_ = design()
    if canonical(spec) != (root / "design.json").read_bytes():
        raise ValueError("changed protocol")
    record = read("worker.json")
    if (
        record["protocol"] != PIN
        or record["attempts"] != 1
        or record["readiness"]["passed"] is not True
    ):
        raise ValueError("unexpected execution")
    with open_release(
        root / "journal",
        scope="synthetic",
        artifacts={ORIGINAL: MODEL},
        slots=4096,
        concurrency=1,
        q8=True,
    ) as pair:
        if pair.active_digest != ORIGINAL or pair.release_generation != 1:
            raise ValueError("release drift")
        history = [
            a
            for (a,) in pair._journal.db.execute(
                "SELECT action FROM history ORDER BY id"
            )
        ]
    candidate = root / "candidate.gguf"
    digest = sha(candidate)
    meta = read("training.json")
    if (
        digest == ORIGINAL
        or digest != (root / "candidate.sha256").read_text().strip()
        or meta["model"] != ORIGINAL
        or meta["profile_sha256"] != spec["profile"]
        or meta["budget"] != spec["budget"]
    ):
        raise ValueError("wrong artifact")
    expected = []
    for prompt, key in spec["training"]:
        x, y = tokenize([prompt, prompt + key + "\n"])
        assert y[: len(x)] == x
        expected.extend((tuple(y[:j]), y[j]) for j in range(len(x), len(y)))
    if sorted(expected) != sorted((tuple(r["x"]), r["target"]) for r in meta["rows"]):
        raise ValueError("non-training decision in fit")
    summary = {
        "candidate": digest,
        "original": ORIGINAL,
        "history": history,
        "outcome": record["outcome"],
    }
    for tag, assessment in (("worker", panel), ("extended", extra)):
        measured = assessment.measure(BUILD, (MODEL, ORIGINAL), (candidate, digest))
        assessment.check_domain_evidence(measured)
        if (
            tag == "worker"
            and record["assessment"] is not None
            and record["assessment"] != measured
        ):
            raise ValueError("worker result changed after restart")
        summary[tag] = summarize(spec, measured, tag == "extended")
        summary[tag + "_passed"] = measured["passed"]
        (root / (tag + "-reloaded.json")).write_bytes(canonical(measured))
        print(tag, summary[tag]["comparisons"], flush=True)
    if sha(MODEL) != ORIGINAL or sha(candidate) != digest:
        raise ValueError("source drift")
    (root / "summary.json").write_text(json.dumps(summary, indent=2))


if __name__ == "__main__":
    run(Path(sys.argv[1]))
