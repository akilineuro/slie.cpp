"""Direct greedy INT4 answers on the frozen training and development panels."""
import json
import os
from pathlib import Path
import sys

from paired_start import ROOT, WIDTHS, build, validate, fit, r, check, transfer
from zero_transfer import panel, DEST
from audit_zero import pair_report, range_checks


def generate(path, spec):
    with r.c.Engine(r.MODEL, backend="metal", slots=3072, concurrency=8,
                    public_prefix=spec["prefix"], kv_format="int4") as e:
        check(Path(e._lib._name).samefile(os.environ["SLIE_LIBRARY"]), "library")
        raw = path.read_bytes()
        slot = e._stage(path, raw[-32:].hex(), raw[88:120].hex(), final_down=True)
        try:
            start = e.stats()["processed"]
            bank = transfer.collect(e, slot, spec)
            check(e.stats()["processed"] - start == sum(n - 2048 + len(row) - 1
                  for n,row in zip(spec["lengths"], bank, strict=True)), "cost")
            return bank
        finally:
            check(e._retire(slot), "retire")


def audit(run):
    plan, _ = build()
    check(plan == r.read(ROOT / "plan.json"), "fit manifest")
    spec = panel()
    ids = sum(spec["pairs"], []) + list(range(1312,1440))
    selected = dict(spec, tasks=[spec["tasks"][i] for i in ids],
                    lengths=[spec["lengths"][i] for i in ids])
    history = r.read(fit.BASE / "int4.json")
    check(r.read(DEST / "parent/plan.json") == dict(spec, adapter=r.t.digest(fit.PARENT)), "parent")
    banks = {"parent":[history[i] for i in ids[:16]] + r.read(DEST / "parent/int4-fresh.json")}
    for w in WIDTHS:
        validate(plan, w)
        path = ROOT / f"{w}.slie"
        dest = ROOT / f"{w}-answers.json"
        manifest = dict(panel=selected, adapter=r.t.digest(path), script=r.t.digest(__file__))
        if run:
            check(not dest.exists(), "exists")
            bank = generate(path, selected)
            with dest.open("x") as f:
                json.dump(dict(manifest=manifest, bank=bank), f)
        data = r.read(dest)
        check(data["manifest"] == manifest, "answer manifest")
        banks[str(w)] = data["bank"]
        print("verified traces", w, flush=True)
    pieces = transfer.vocabulary(r.BUILD / "slie", r.MODEL,
        {x[0] for bank in banks.values() for row in bank for x in row})
    rules, grades, extras = {}, {}, {}
    for name,bank in banks.items():
        grades[name], extras[name] = [], []
        for j,(task,n,row) in enumerate(zip(selected["tasks"], selected["lengths"], bank, strict=True)):
            key = tuple(task[:4])
            if key not in rules:
                rules[key] = transfer.specification(task)[1:]
            line = transfer.line(row, pieces, n)
            def grade(fn):
                a,b = [fn(*task[2:4], line, rule, limit=64) for rule in rules[key]]
                check(a == b, "specifications")
                return a.status
            status = grade(transfer.verify)
            grades[name].append(status)
            if status == "unsupported" and grade(range_checks.verify) == "pass":
                extras[name].append(j)
        report = {}
        for label,lo,hi in (("training",0,16), ("original",16,80), ("paraphrase",80,144)):
            score = pair_report(grades["parent"], grades[name], [(i,i+1) for i in range(lo,hi,2)])
            report[label] = dict(score, keep=grades[name][lo:hi:2].count("pass"),
                                 remove=grades[name][lo+1:hi:2].count("pass"))
        lost = [j for j in extras["parent"] if grades[name][j] != "pass" and j not in extras[name]]
        passed = not lost and report["training"]["after"] == 8 and all(
            not v["individual_losses"] for v in report.values())
        print(json.dumps(dict(name=name, passed=passed, results=report, extra_losses=lost)), flush=True)


if __name__ == "__main__":
    check(sys.argv[1:] in (["run"], ["audit"]), "mode")
    audit(sys.argv[1] == "run")
