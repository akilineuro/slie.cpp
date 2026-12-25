"""Contrast local versus global quantities with the same identifiers and multiplier."""

from experiments.phase_j_capture import MODEL, OUT, capture, references, save


def tasks():
    pairs = [
        ("lamps", "candles"),
        ("phones", "cases"),
        ("towels", "sheets"),
        ("pens", "pads"),
        ("tiles", "boards"),
        ("bikes", "cars"),
        ("packs", "bags"),
        ("forks", "knives"),
        ("bottles", "cups"),
        ("socks", "shoes"),
        ("tickets", "passes"),
        ("bread", "butter"),
        ("caps", "hats"),
        ("boxes", "crates"),
        ("shirts", "skirts"),
        ("notes", "coins"),
    ]
    for i, ((a, b), k) in enumerate(
        zip(
            pairs,
            [7, 82, 3, 215, 46, 6, 19, 378, 126, 59, 4, 33, 8, 217, 54, 85],
            strict=True,
        )
    ):
        descriptions = [
            [
                f"Each of {k} shops has {a} and {b}. Count everything.",
                f"Each of {k} shops has {a} items and loses {b} items. Count what remains.",
                f"Each of {k} shops has {a}. Add {b} only once for all shops. Count everything.",
                f"There are {a} items in total. Each of {k} shops takes {b}. Count what remains.",
            ],
            [
                f"Over {k} days we receive {a} and {b} per day. Calculate the total.",
                f"Over {k} days we receive {a} per day and spend {b} per day. Calculate the net change.",
                f"Over {k} days we receive {a} per day plus a one-time payment of {b}. Calculate the total.",
                f"Over {k} days we spend {b} per day from an initial balance of {a}. Calculate the balance left.",
            ],
            [
                f"Take {k} copies of the sum of {a} and {b}.",
                f"Take {k} copies of the result of subtracting {b} from {a}.",
                f"Add {b} to {k} copies of {a}.",
                f"Subtract {k} copies of {b} from {a}.",
            ],
            [
                f"At {k} sites count {a} per site plus {b} per site.",
                f"At {k} sites count {a} per site minus {b} per site.",
                f"At {k} sites count {a} per site plus {b} in total.",
                f"At {k} sites count {a} in total minus {b} per site.",
            ],
        ]
        for op, text in enumerate(descriptions[i % 4]):
            yield [
                op,
                k,
                a,
                b,
                f'def calculate({a}: int, {b}: int) -> int:\n    """{text}"""\n    return',
            ]


def run():
    out = OUT / "contrast"
    out.mkdir()
    examples = list(tasks())
    refs = list(references(examples))
    paths = []
    for tag in ("catalog", "plain"):
        for j, (t, options) in enumerate(zip(examples, refs, strict=True)):
            answer = options[1 if t[0] in (0, 1) else 0]
            paths.append(
                {
                    "bank": "contrast",
                    "tag": tag,
                    "index": j,
                    "prompt": t[-1],
                    "ids": answer[1],
                    "repair": True,
                }
            )
    save(out / "paths.json", paths)
    capture(paths, MODEL, out)


if __name__ == "__main__":
    run()
