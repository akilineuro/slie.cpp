"""Evaluate new contrast sets only after the incremental repair is sealed."""

from bake_heads_eval import generate

from experiments.phase_c_compare import ROOT
from experiments.phase_i_capture import MODEL, G, panels
from experiments.phase_i_compare import (
    CANDIDATE,
    HEADERS,
    OUT,
    grade,
    read,
    save,
    score,
    sealed,
    sha,
)


def tasks():
    pairs = [
        ("plates", "glasses"),
        ("socks", "gloves"),
        ("oranges", "pears"),
        ("bolts", "nuts"),
        ("cards", "coins"),
        ("tickets", "vouchers"),
        ("shirts", "jackets"),
        ("belts", "caps"),
        ("markers", "pads"),
        ("chairs", "tables"),
        ("boxes", "bags"),
        ("pins", "clips"),
        ("spools", "rolls"),
        ("pens", "pencils"),
        ("bottles", "cans"),
        ("boots", "shoes"),
    ]
    for i, ((a, b), k) in enumerate(
        zip(
            pairs,
            [23, 7, 412, 65, 9, 152, 38, 5, 314, 42, 6, 89, 74, 8, 107, 31],
            strict=True,
        )
    ):
        groups = [
            [
                f"At {k} depots we counted {a} per depot and {b} per depot. How many items overall?",
                f"At {k} depots the initial count was {a} per depot. Each depot lost {b}. How many items remain overall?",
                f"At {k} depots we counted {a} per depot and {b} across all depots combined. How many items overall?",
                f"At {k} depots the initial count was {a} across all depots combined. Each depot lost {b}. How many items remain overall?",
            ],
            [
                f"Add {b} to {a} first. Repeat that entire sum {k} times and total it.",
                f"Subtract {b} from {a} first. Repeat that entire difference {k} times and total it.",
                f"Add {b} only once, after summing {k} copies of {a}.",
                f"Subtract {k} copies of {b} from a single quantity {a}.",
            ],
            [
                f"Batch {801 + i} contains {k} packs. Each pack has {b} plus {a}. Count the units in the batch.",
                f"Batch {801 + i} contains {k} packs. Reduce the {a} units in each pack by {b} units per pack. Count all remaining units.",
                f"Batch {801 + i} has {b} spare units in addition to {k} packs of {a} units each. Count all units.",
                f"Batch {801 + i} starts with {a} units. We send out {k} packs of {b} units each. Count units left.",
            ],
            [
                f"Calculate the total from {a} per day and {b} per day over {k} days.",
                f"Calculate the net change over {k} days with daily gains of {a} and daily losses of {b}.",
                f"Calculate the total from {a} per day over {k} days plus a one-time bonus of {b}.",
                f"Calculate the balance after {k} days with an opening balance of {a} and daily costs of {b}.",
            ],
        ]
        for op, text in enumerate(groups[i % 4]):
            yield [
                op,
                k,
                a,
                b,
                f'def summarize({a}: int, {b}: int) -> int:\n    """{text}"""\n    return',
            ]


def run():
    plan = sealed()
    rows = list(tasks())
    prompts = [r[-1] for r in rows]
    known = {t[-1] for _, _, tasks_, _, _ in panels() for t in tasks_}
    for stage in ("rehearsal", "protect", "repair"):
        known.update(r["text"] for r in read(ROOT / stage / "data.json")["rows"])
    if len(set(prompts)) != 64 or set(prompts) & known:
        raise ValueError("overlap")
    models = {"G": G / "proposal.gguf", "H": MODEL, "I": CANDIDATE}
    digests = {k: sha(v) for k, v in models.items()}
    if digests != {
        "G": read(G / "frozen.json")["model"],
        "H": plan["parent"],
        "I": plan["model"],
    }:
        raise ValueError("model changed")
    out = OUT / "unseen"
    out.mkdir()
    save(out / "tasks.json", rows)
    save(
        out / "manifest.json",
        {"models": digests, "tasks": sha(out / "tasks.json"), "known": len(known)},
    )
    results = []
    summary = {}
    for tag in ("plain", "catalog"):
        passed = [{} for _ in rows]
        for name, model in models.items():
            answers = generate(model, HEADERS[tag], prompts)
            save(out / f"{tag}.{name}.json", answers)
            for flags, t, a in zip(passed, rows, answers, strict=True):
                flags[name] = bool(grade("fresh", dict(task=t, **a)))
            print(tag, name, sum(x[name] for x in passed), flush=True)
        summary[tag] = score(passed)
        results.extend(passed)
    summary["overall"] = score(results)
    save(out / "report.json", {"scores": summary, "passed": results})


if __name__ == "__main__":
    run()
