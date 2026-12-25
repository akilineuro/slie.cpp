"""Post-freeze transfer test on matched scope and sign contrasts."""

from bake_heads_eval import generate

from experiments.phase_c_compare import ROOT
from experiments.phase_j_capture import historical
from experiments.phase_j_compare import (
    CANDIDATE,
    HEADERS,
    MODEL,
    OUT,
    frozen,
    grade,
    read,
    save,
    sha,
    summary,
)


def tasks():
    pairs = [
        ("plates", "napkins"),
        ("pens", "erasers"),
        ("sacks", "baskets"),
        ("coins", "gems"),
        ("bowls", "spoons"),
        ("pencils", "rulers"),
        ("bundles", "ribbons"),
        ("tokens", "credits"),
        ("socks", "scarves"),
        ("shirts", "ties"),
        ("jackets", "gloves"),
        ("chips", "points"),
        ("chairs", "lamps"),
        ("bottles", "cups"),
        ("postcards", "stamps"),
        ("tickets", "coupons"),
    ]
    for i, ((a, b), k) in enumerate(
        zip(
            pairs,
            [37, 8, 213, 46, 9, 104, 58, 7, 321, 16, 4, 137, 5, 73, 156, 22],
            strict=True,
        )
    ):
        forms = [
            [
                f"In a network of {k} branches, every branch has {a} items of one kind and {b} of another. Find the network total.",
                f"In a network of {k} branches, every branch has {a} items and discards {b}. Find the total left.",
                f"In a network of {k} branches, every branch has {a} items. Another {b} are held centrally. Find the network total.",
                f"In a network of {k} branches, the combined supply is {a} items. Every branch uses {b}. Find the total left.",
            ],
            [
                f"Find the sum of {a} and {b} before multiplying the whole result by {k}.",
                f"Find how much is left when {b} is taken from {a}, then multiply that whole result by {k}.",
                f"Multiply just {a} by {k} before adding {b}.",
                f"Multiply just {b} by {k} before subtracting that product from {a}.",
            ],
            [
                f"Shipment ID {981 + i}. Each of {k} parcels contains {a} plus {b}. How many units are shipped?",
                f"Shipment ID {981 + i}. Take {b} units out of each of {k} parcels initially containing {a} units apiece. How many units are shipped?",
                f"Shipment ID {981 + i}. Send {b} loose units alongside {k} parcels of {a} each. How many units are shipped?",
                f"Shipment ID {981 + i}. We started with {a} units in all. How many remain after sending {k} parcels of {b} units each?",
            ],
            [
                f"For {k} rounds, score {a} points and a bonus of {b} every round. Return the total.",
                f"For {k} rounds, score {a} points and pay a penalty of {b} every round. Return the net score.",
                f"For {k} rounds, score {a} points each round and receive a bonus of {b} at the end only. Return the total.",
                f"Start with {a} points. Pay a penalty of {b} every round for {k} rounds. Return the final score.",
            ],
        ]
        for op, text in enumerate(forms[i % 4]):
            yield [
                op,
                k,
                a,
                b,
                f'def compute({a}: int, {b}: int) -> int:\n    """{text}"""\n    return',
            ]


def run():
    plan = frozen()
    rows = list(tasks())
    prompts = [t[-1] for t in rows]
    known = {t[-1] for _, _, ts, _ in historical() for t in ts}
    known.update(r["prompt"] for r in read(OUT / "contrast/paths.json"))
    for stage in ("rehearsal", "protect", "repair"):
        known.update(r["text"] for r in read(ROOT / stage / "data.json")["rows"])
    if len(set(prompts)) != 64 or known.intersection(prompts):
        raise ValueError("prompt overlap")
    out = OUT / "unseen"
    out.mkdir()
    save(out / "tasks.json", rows)
    save(
        out / "manifest.json",
        {
            "I": plan["parent"],
            "J": plan["model"],
            "tasks": sha(out / "tasks.json"),
            "known": len(known),
        },
    )
    cases = []
    scores = {}
    for tag in ("plain", "catalog"):
        flags = []
        for name, model in (("I", MODEL), ("J", CANDIDATE)):
            answers = generate(model, HEADERS[tag], prompts)
            save(out / f"{tag}.{name}.json", answers)
            flags.append(
                [
                    bool(grade("fresh", dict(task=t, **r)))
                    for t, r in zip(rows, answers, strict=True)
                ]
            )
        pairs = list(zip(*flags, strict=True))
        scores[tag] = summary(pairs)
        print(tag, scores[tag], flush=True)
        cases.extend(pairs)
    scores["overall"] = summary(cases)
    scores["operation"] = [summary(cases[i::4]) for i in range(4)]
    if plan != frozen():
        raise ValueError("checkpoint drift")
    save(out / "report.json", {"scores": scores, "pairs": cases})


if __name__ == "__main__":
    run()
