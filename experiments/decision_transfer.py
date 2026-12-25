"""Audit compact replay on previous panels, near variants and unseen function names."""

import json
import os
import sys
from pathlib import Path

import decision_fit as fit
import operation_near as near
from operation_transfer import NUMERIC, PANELS, check, r, transfer
from slie_cpp.retention import compare

ROOT = Path("runs/decision-fit-01")
NEAR = Path("runs/operation-near-01")
OLD = near.SOURCE
CONTROLS = ("parent", "digit", "guarded")
RESERVED = {"sample_every": (368, 384), "take_stride": (384, 400)}


def setup():
    recipe = fit.run(ROOT, False)
    before = r.read(OLD / "plan.json")
    follow = r.read(NEAR / "plan.json")
    for spec in (before, follow):
        for path, digest in spec["inputs"].items():
            check(r.t.digest(path) == digest, "prior input drift " + path)
    prefix = before["prefix"]
    tasks = before["tasks"] + follow["tasks"] + recipe["tests"]
    check(
        prefix == follow["prefix"] and len({t[-1] for t in tasks}) == len(tasks) == 400,
        "overlap",
    )
    head, *rows = r.encode([prefix] + [prefix + t[-1] for t in recipe["tests"]])
    check(
        len(head) == 2048
        and len(rows) == 32
        and all(row[:2048] == head and 2048 < len(row) <= 2144 for row in rows),
        "prefix",
    )
    paths = dict(
        parent=fit.base.PARENT,
        digit=fit.prior.previous.CONTROL / "digit.slie",
        guarded=fit.ROOT / "guarded.slie",
        compact=ROOT / "compact.slie",
    )
    formats = before["formats"]
    files = [
        __file__,
        ROOT / "plan.json",
        OLD / "plan.json",
        NEAR / "plan.json",
        *paths.values(),
        transfer.__file__,
        os.environ["SLIE_LIBRARY"],
        *(
            folder / f"{fmt}-{arm}.json"
            for folder in (OLD, NEAR)
            for fmt in formats
            for arm in CONTROLS
        ),
        *(
            NUMERIC / f"{fmt}-{arm}.json"
            for fmt in formats
            for arm in ("parent", "digit")
        ),
    ]
    ordinal = r.read(fit.prior.previous.CONTROL / "plan.json")["kept"]
    protected = [112 + i for i in ordinal] + [240 + i for i in before["selected"]]
    check(len(set(protected)) == 14, "replay selection")
    return dict(
        tasks=tasks,
        prefix=prefix,
        formats=formats,
        protected=protected,
        lengths=before["lengths"] + follow["lengths"] + list(map(len, rows)),
        inputs={str(p): r.t.digest(p) for p in files},
    ), paths


def generate(out, spec, paths):
    out.mkdir(mode=0o700, exist_ok=False)
    (out / "plan.json").write_text(json.dumps(spec))
    for fmt in spec["formats"]:
        with r.c.Engine(
            r.MODEL,
            backend="metal",
            slots=3072,
            concurrency=8,
            public_prefix=spec["prefix"],
            kv_format=fmt,
        ) as e:
            check(Path(e._lib._name).samefile(os.environ["SLIE_LIBRARY"]), "library")
            for name, path in paths.items():
                raw = path.read_bytes()
                slot = e._stage(
                    path, raw[-32:].hex(), raw[88:120].hex(), final_down=True
                )
                try:
                    start = 0 if name == "compact" else 336
                    rows = transfer.collect(
                        e, slot, dict(spec, tasks=spec["tasks"][start:])
                    )
                    (out / f"{fmt}-{name}.json").write_text(json.dumps(rows))
                    print(fmt, name, len(rows), file=sys.stderr, flush=True)
                finally:
                    check(e._retire(slot), "retire")


def evaluate(tasks, protected, grades):
    groups = {
        key: list(range(lo, hi))
        for key, (lo, hi) in {**PANELS, "near": (336, 368), **RESERVED}.items()
    }
    groups["protected"] = protected
    groups["ordinal_replay"] = protected[:8]
    groups["drop_replay"] = protected[8:]
    parent = grades["parent"]
    outputs = {}
    for arm, child in grades.items():
        if arm == "parent":
            continue
        report = {}
        for label, indices in groups.items():
            a, b = [[bank[i] for i in indices] for bank in (parent, child)]
            report[label] = transfer.changes(a, b)
            if label in RESERVED:
                cases = {i: tasks[i][0] for i in indices}
                check(
                    list(cases.values()) == ["head"] * 8 + ["drop"] * 8,
                    "reserved order",
                )
                review = compare(
                    cases,
                    dict(zip(indices, a)),
                    dict(zip(indices, b)),
                    acquire=("head",),
                    retain=("drop",),
                )
                report[label].update(
                    passed=review.passed,
                    missing=review.insufficient,
                    skills={k: vars_for_group(v) for k, v in review.groups},
                )
        passed = all(report[k]["passed"] for k in RESERVED) and not any(
            x["losses"] for x in report.values()
        )
        outputs[arm] = dict(passed=passed, panels=report)
    return outputs


def vars_for_group(row):
    return dict(
        total=row.total,
        kept=row.kept,
        gained=row.gained,
        lost=row.lost,
        unsupported=row.unsupported,
    )


def audit(out, spec, paths):
    check(spec == r.read(out / "plan.json"), "plan drift")
    rules = [transfer.specification(t)[1:] for t in spec["tasks"]]
    for fmt in spec["formats"]:
        banks = {k: r.read(out / f"{fmt}-{k}.json") for k in paths}
        for k in CONTROLS:
            file = f"{fmt}-{k}.json"
            check(
                len(banks[k]) == 64 and banks[k][:32] == r.read(NEAR / file),
                "near control drift",
            )
            bank = r.read(OLD / file)
            if k != "guarded":
                bank = r.read(NUMERIC / file) + bank
            banks[k] = bank + banks[k]
        pieces = transfer.vocabulary(
            r.BUILD / "slie",
            r.MODEL,
            {x[0] for bank in banks.values() for row in bank for x in row},
        )
        grades = {}
        for name, bank in banks.items():
            results = []
            for row, n, t, checks in zip(
                bank, spec["lengths"], spec["tasks"], rules, strict=True
            ):
                line = transfer.line(row, pieces, n)
                a, b = [transfer.verify(*t[2:4], line, fn, limit=64) for fn in checks]
                check(a == b, "oracle disagreement")
                results.append(a.status)
            grades[name] = results
        yield dict(format=fmt, arms=evaluate(spec["tasks"], spec["protected"], grades))


if __name__ == "__main__":
    check(sys.argv[1] in ("run", "audit"), "mode")
    spec, paths = setup()
    out = Path(sys.argv[2])
    if sys.argv[1] == "run":
        generate(out, spec, paths)
    for row in audit(out, spec, paths):
        print(json.dumps(row), flush=True)
