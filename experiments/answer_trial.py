"""One offline comparison with fixed task, planning and checkpoint budgets."""

import subprocess
import sys
from pathlib import Path

from slie_cpp.evaluation.checkpoint import counts
from slie_cpp.releases import open_release

from experiments.routing_compare import (
    BUILD,
    MODEL,
    ORIGINAL,
    OfflineWorker,
    canonical,
    prepare_panel,
    read,
    run_arm,
    scores,
    sha,
    tokenize,
)

ARMS = ("decision", "sequence")
TASKS = (
    (
        "Meru",
        ("flint", "moss"),
        "read and write permissions as two booleans",
        "",
        (" True, False", " False, True"),
    ),
    (
        "Oryn",
        ("reed", "slate"),
        "left and right signals as two bits",
        " (",
        ("1, 0)", "0, 1)"),
    ),
)


def tasks(names, reword=False):
    rows = []
    for project, labels, specification, start, answers in TASKS:
        for i, name in enumerate(names):
            label = labels[i % 2]
            doc = (
                f"For {project}, give {specification} when the tag is {label}."
                if reword
                else f"{project} tag {label}. Return {specification}."
            )
            prompt = (
                f'def {project.lower()}_{name}():\n    """{doc}"""\n    return{start}'
            )
            rows.append((prompt, answers[i % 2]))
    return rows


def setup():
    training = tasks(["oak", "elm", "ash", "fir"])
    transfer = tasks(["acorn", "birch", "alder", "hazel"]) + tasks(
        ["maple", "larch", "beech", "willow"], True
    )
    design, panel, proposal, controls, bank, verified, independent = prepare_panel(
        training, transfer, single=False
    )
    examples = [(x, y[:1]) for x, y in proposal] + controls
    traces = scores(MODEL, examples, BUILD)
    repairs, replay, pairs = [], [], []
    for i, ((x, y), trace) in enumerate(zip(examples, traces, strict=True)):
        if trace[0][0] == trace[0][1]:
            replay.append((x, y))
        elif i < len(training):
            repairs.append((x, y))
            prompt, key = training[i]
            other = training[i ^ 1][1]
            a, b = tokenize([prompt + k + "\n" for k in (key, other)])
            if a[: len(x)] != x or b[: len(x)] != x:
                raise ValueError("changed prompt encoding")
            pairs.append({"x": x, "chosen": a[len(x) :], "other": b[len(x) :]})
    if not all(
        any(x in [r[0] for r in repairs] for x, _ in proposal[i : i + 4])
        for i in (0, 4)
    ):
        raise ValueError("missing repairs for a task")
    design.update(
        arms=ARMS,
        repairs=repairs,
        replay=replay,
        pairs=pairs,
        rule="Same verified planning, automatic masks, step and coordinate caps. Require worker checks, panel pass, exact gains per task per context, zero losses and both labels per unseen template. Offline only.",
    )
    return design, panel, repairs, replay, bank, verified, independent


class PairedWorker(OfflineWorker):
    def _fit_input(self, rows):
        data = super()._fit_input(rows)
        data["answer_pairs"] = read(self.directory.parent / "design.json")["pairs"]
        return data


def freeze(root):
    data = setup()[0]
    root.mkdir(parents=True)
    (root / "design.json").write_bytes(canonical(data))
    print(sha(root / "design.json"), len(data["pairs"]), flush=True)


def run(root, pin, restart):
    args = setup()
    design, panel, *_ = args
    if (
        sha(root / "design.json") != pin
        or canonical(design) != (root / "design.json").read_bytes()
    ):
        raise ValueError("design drift")
    if not restart:
        for arm, worker in zip(ARMS, (OfflineWorker, PairedWorker), strict=True):
            run_arm(root, arm, *args, worker_type=worker, verify=True)
        subprocess.run([sys.executable, __file__, root, "restart", pin], check=True)
        return
    summary = {}
    masks = []
    for arm in ARMS:
        folder = root / arm
        with open_release(
            folder / "journal",
            scope="synthetic",
            artifacts={ORIGINAL: MODEL},
            slots=4096,
            concurrency=1,
            q8=True,
        ) as release:
            if release.active_digest != ORIGINAL or release.release_generation != 1:
                raise ValueError("unexpected promotion")
        meta = read(folder / "training.json")
        candidate = folder / "candidate.gguf"
        digest = (folder / "candidate.sha256").read_text().strip()
        if (
            meta.get("answer_pairs") != (design["pairs"] if arm == "sequence" else None)
            or meta["model"] != ORIGINAL
            or meta["budget"] != design["budget"]
            or meta["profile_sha256"] != design["profile"]
            or sha(candidate) != digest
            or sha(MODEL) != ORIGINAL
        ):
            raise ValueError("fit mismatch")
        expected = sorted(
            (tuple(x), y[0], kind == "repairs")
            for kind in ("repairs", "replay")
            for x, y in design[kind]
        )
        actual = sorted(
            (tuple(r["x"]), r["target"], r["repair"])
            for r in meta["rows"]
            if r.get("guard") != "profile"
        )
        selection = read(folder / "selection.json")
        if (
            expected != actual
            or len(meta["rows"]) != len(expected) + args[4].limit
            or [
                {k: v for k, v in r.items() if k != "winner"} for r in selection["rows"]
            ]
            != meta["rows"]
            or any(len(m) > design["budget"] for m in selection["mask"].values())
        ):
            raise ValueError("training decisions drifted")
        masks.append((meta["rows"], selection["mask"]))
        measured = panel.measure(BUILD, (MODEL, ORIGINAL), (candidate, digest))
        panel.check_domain_evidence(measured)
        if sha(candidate) != digest or sha(MODEL) != ORIGINAL:
            raise ValueError("model drift")
        (folder / "restart.json").write_bytes(canonical(measured))
        results = measured["comparisons"]["original"]
        worker = read(folder / "worker.json")["status"]
        tasks_report = breakdown(results)
        summary[arm] = {
            "worker": worker,
            "meets_criteria": (
                worker[1] == "offline comparison cannot approve"
                and measured["passed"]
                and all(
                    t["after"] > t["before"] and not t["losses"] and t["balanced"]
                    for mode in tasks_report.values()
                    for t in mode.values()
                )
            ),
            "original_active": True,
            "assessment": measured["passed"],
            "complete": counts(measured["comparisons"])["original"],
            "tasks": tasks_report,
        }
        print(arm, summary[arm]["complete"], flush=True)
    if masks[0] != masks[1]:
        raise ValueError("unequal decisions or masks")
    (root / "summary.json").write_bytes(canonical(summary))


def breakdown(results):
    report = {}
    for mode in ("plain", "catalog"):
        rows = results[mode]["held_out"]
        if len(rows) != 16:
            raise ValueError("incomplete transfer")
        report[mode] = {}
        for j, (name, *_) in enumerate(TASKS):
            groups = [rows[i : i + 4] for i in (4 * j, 8 + 4 * j)]
            report[mode][name] = {
                "before": sum(a for g in groups for a, b in g),
                "after": sum(b for g in groups for a, b in g),
                "losses": sum(a and not b for g in groups for a, b in g),
                "balanced": all(
                    any(b for a, b in g[k::2]) for g in groups for k in (0, 1)
                ),
            }
    return report


if __name__ == "__main__":
    root = Path(sys.argv[1])
    if sys.argv[2] == "freeze":
        freeze(root)
    elif sys.argv[2] in ("fit", "restart"):
        run(root, sys.argv[3], sys.argv[2] == "restart")
    else:
        raise ValueError("expected freeze, fit or restart")
