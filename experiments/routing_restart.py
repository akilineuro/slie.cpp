"""Read-only scoring in a fresh interpreter, with no deployment or fitting."""

import sys
from pathlib import Path

from slie_cpp.evaluation.checkpoint import canonical, counts
from slie_cpp.evaluation.engine import sha
from slie_cpp.releases import open_release

from experiments.domain_attribution_report import read
from experiments.routing_compare import ARMS, BUILD, MODEL, ORIGINAL, setup

PIN = "84079c3023105179044df3a5c136eb87e3dc061a13ca51e11dca9e0696b68476"


def transfer(rows, labels):
    if len(rows) != len(labels) or len(rows) != 8:
        raise ValueError("incomplete transfer")
    result = {}
    for start, tag in ((0, "names"), (4, "wording")):
        group = rows[start : start + 4]
        keys = labels[start : start + 4]
        if sorted(keys) != [" False"] * 2 + [" True"] * 2:
            raise ValueError("unbalanced keys")
        result[tag] = {
            k.strip(): sum(
                after and label == k
                for (_, after), label in zip(group, keys, strict=True)
            )
            for k in (" True", " False")
        }
    return result


def run(root):
    if sha(root / "design.json") != PIN:
        raise ValueError("frozen design changed")
    design, panel, _, _, bank, _, _ = setup()
    frozen = read(root / "design.json")
    if any(canonical(v) != canonical(frozen[k]) for k, v in design.items()):
        raise ValueError("changed replay policy")
    summary = {}
    expected = sorted(
        (tuple(x), y[0], repair)
        for key, repair in (("repairs", True), ("replay", False))
        for x, y in frozen[key]
    )
    for arm in ARMS:
        folder = root / arm
        worker = read(folder / "worker.json")
        with open_release(
            folder / "journal",
            scope="synthetic",
            artifacts={ORIGINAL: MODEL},
            slots=4096,
            concurrency=1,
            q8=True,
        ) as recovered:
            if recovered.active_digest != ORIGINAL or recovered.release_generation != 1:
                raise ValueError("unexpected release after restart")
            actions = [
                a
                for (a,) in recovered._journal.db.execute(
                    "SELECT action FROM history ORDER BY id"
                )
            ]
        candidate = folder / "candidate.gguf"
        if not candidate.exists():
            if worker["readiness"]["passed"]:
                raise ValueError("missing candidate")
            summary[arm] = {
                "worker": worker["status"],
                "blockers": worker["readiness"]["blockers"],
            }
            continue
        digest = (folder / "candidate.sha256").read_text().strip()
        meta = read(folder / "training.json")
        actual = sorted(
            (tuple(r["x"]), r["target"], r["repair"])
            for r in meta["rows"]
            if r.get("guard") != "profile"
        )
        if (
            actual != expected
            or meta["model"] != ORIGINAL
            or meta["profile_sha256"] != bank.profile
            or meta["budget"] != design["budget"]
            or len(meta["rows"]) != len(actual) + bank.limit
            or sha(candidate) != digest
            or sha(MODEL) != ORIGINAL
        ):
            raise ValueError("mismatched fit")
        measured = panel.measure(BUILD, (MODEL, ORIGINAL), (candidate, digest))
        panel.check_domain_evidence(measured)
        if sha(candidate) != digest or sha(MODEL) != ORIGINAL:
            raise ValueError("source drift")
        (folder / "restart.json").write_bytes(canonical(measured))
        by_mode = {
            mode: transfer(
                groups["held_out"], [a for _, a in design["groups"]["held_out"]]
            )
            for mode, groups in measured["comparisons"]["original"].items()
        }
        balanced = all(
            n > 0
            for mode in by_mode.values()
            for template in mode.values()
            for n in template.values()
        )
        summary[arm] = {
            "worker": worker["status"],
            "active_after_restart": ORIGINAL,
            "history": actions,
            "assessment_passed": measured["passed"],
            "transfer_balanced": balanced,
            "first": counts(measured["first_token"])["original"],
            "complete": counts(measured["comparisons"])["original"],
            "transfer": by_mode,
            "losses": {
                mode: {
                    group: [i for i, (a, b) in enumerate(rows) if a and not b]
                    for group, rows in groups.items()
                }
                for mode, groups in measured["comparisons"]["original"].items()
            },
        }
        print("restart", arm, summary[arm]["complete"], flush=True)
    (root / "summary.json").write_bytes(canonical(summary))


if __name__ == "__main__":
    run(Path(sys.argv[1]))
