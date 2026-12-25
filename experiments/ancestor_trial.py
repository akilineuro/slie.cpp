"""Freeze independent decisions before fitting two matched offline branches."""

import json
import subprocess
import sys
from pathlib import Path

from slie_cpp.evaluation.engine import sha
from slie_cpp.guard_audit import native_decisions, scores

from experiments.profile_trial import BUILD, MODEL, splits

PROFILE = Path("runs/sensitivity-01/a32.npz")
HEADER = (
    "This is a collection of independent short questions. Read the current question carefully. "
    "Give the requested answer on one line without an explanation. Do not refer to other questions. "
    "Each item is separate. Some items describe fictional systems, and others concern common facts, logic, or computer programming. "
    "Pay attention to the subject named in the question and ignore unrelated details.\n\n"
)


def panels():
    groups = {}
    for task, domain, field, values, test, names in (
        (
            "A",
            "Neral",
            "badge",
            ("copper", "silver"),
            "entry permitted",
            "Ivo Tess Rae Pax Orin Uma Cole Mira Ian Zoe Neil Kira Sol Ben Mae Juno",
        ),
        (
            "B",
            "Vesk",
            "tone",
            ("bass", "treble"),
            "signal valid",
            "Lio Jude Ada Bryn Sia Otis Elle Emre Nia Kip Zed Cleo Hugh Kai June Finn",
        ),
    ):
        for j, (split, template) in enumerate(
            (
                (
                    "train",
                    "{domain} record for {name}. The {field} is {value}. Is {test}? Answer:",
                ),
                (
                    "novel",
                    "{domain} record for {name}. The {field} is {value}. Is {test}? Answer:",
                ),
                (
                    "wording",
                    "Under {domain} rules, is {test} for {name} with a {value} {field}? Answer:",
                ),
                (
                    "distractor",
                    "Archive note: {other} was recorded yesterday. {domain} record for {name}. The {field} is {value}. Is {test}? Answer:",
                ),
            )
        ):
            groups[task + "_" + split] = [
                (
                    template.format(
                        domain=domain,
                        field=field,
                        value=value,
                        other=values[1 - i],
                        name=name,
                        test=test,
                    ),
                    " Yes" if i == 0 else " No",
                )
                for name in names.split()[4 * j : 4 * j + 4]
                for i, value in enumerate(values)
            ]
    groups["logic"] = [
        (q + " Answer:", " Yes" if yes else " No")
        for q, yes in [
            ("Is nine larger than six?", True),
            ("Is eight smaller than three?", False),
            ("If every kite is green, can a kite be non-green?", False),
            ("If no boats are dry, is every boat wet assuming only wet or dry?", True),
            ("Does Python len('tune') equal 4?", True),
            ("In Python, does 7 % 3 equal 0?", False),
            ("Is Madrid located in Norway?", False),
            ("Is Lisbon in Portugal?", True),
            ("Does the word orbit end with t?", True),
            ("Does violin start with w?", False),
            ("Are whales insects?", False),
            ("Does ice normally melt when heated?", True),
        ]
    ]
    groups["facts"] = [
        ("The capital of Sweden is", " Stockholm"),
        ("The capital of Japan is", " Tokyo"),
        ("The opposite of hot is", " cold"),
        ("The opposite of dark is", " light"),
        ("In Python, the keyword that declares a function is", " def"),
        ("The first index of a Python list is", " zero"),
        ("Two plus five equals", " seven"),
        ("The largest planet in the solar system is", " Jupiter"),
    ]
    return groups


def tokenize(texts):
    result = subprocess.check_output(
        [BUILD / "slie", "tokenize-batch", MODEL],
        input="\n".join(t.encode().hex() for t in texts),
        text=True,
    )
    return [list(map(int, line.split())) for line in result.splitlines()]


def prepare(root):
    groups = panels()
    prompts = [p for group in groups.values() for p, y in group]
    if len(prompts) != len(set(prompts)):
        raise ValueError("repeated prompt")
    cal = splits()
    known = {tuple(x) for split in cal for x in split}
    (prefix,) = tokenize([HEADER])
    if len(prefix) < 64:
        raise ValueError("short prefix")
    encoded = {}
    for mode, header in (("plain", ""), ("header", HEADER)):
        encoded[mode] = {}
        for group, items in groups.items():
            rows = []
            raw = tokenize([header + text for p, y in items for text in (p, p + y)])
            for (p, y), x, full in zip(items, raw[::2], raw[1::2], strict=True):
                if (
                    full[:-1] != x
                    or tuple(x) in known
                    or (header and x[: len(prefix)] != prefix)
                ):
                    raise ValueError((group, p, y))
                known.add(tuple(x))
                rows.append({"x": x, "target": full[-1]})
            encoded[mode][group] = rows
    data = {
        "model": sha(MODEL),
        "profile": sha(PROFILE),
        "header": HEADER,
        "header_tokens": len(prefix),
        "cases": groups,
        "encoded": encoded,
        "budget": 1024,
        "guards": [x for i, x in enumerate(cal[0]) if i % 8 < 2],
        "decode": 6,
        "modes": ["plain", "header", "cached"],
        "policy": "Q8 top token and exact stripped first line. Report paired changes from base and parent, complete contrasting pairs, and identical cached outputs. No deployment.",
    }
    root.mkdir()
    with (root / "protocol.json").open("x") as f:
        json.dump(data, f, indent=2)
    print(sha(root / "protocol.json"), len(prompts), len(prefix), flush=True)


def decisions(model, data, task, *, historical=False):
    train = data["encoded"]["plain"][task + "_train"]
    if not historical:
        return native_decisions(model, train, BUILD) + [
            {"x": x, "target": 0, "repair": False} for x in data["guards"]
        ]
    predictions = scores(model, [(r["x"], [r["target"]]) for r in train], BUILD)
    rows = [
        dict(r, repair=p[0][0] != p[0][1])
        for r, p in zip(train, predictions, strict=True)
    ]
    return rows + [{"x": x, "target": 0, "repair": False} for x in data["guards"]]


def fit(root, pin, *, historical=False):
    from slie_cpp.internal_debug import build_candidate, load_decoder
    from slie_cpp.profile import collect

    path = root / "protocol.json"
    if sha(path) != pin:
        raise ValueError("trial changed")
    data = json.loads(path.read_text())
    if sha(MODEL) != data["model"] or sha(PROFILE) != data["profile"]:
        raise ValueError("changed inputs")

    def stage(name, parent, rows, profile, protect=None):
        print(name, sum(r["repair"] for r in rows), flush=True)
        return build_candidate(
            parent,
            rows,
            root / name,
            BUILD,
            profile_path=profile,
            budget=data["budget"],
            line_search=True,
            protect_from=protect,
        )

    parent = stage(
        "A", MODEL, decisions(MODEL, data, "A", historical=historical), PROFILE
    )
    parent_sha = sha(parent)
    rows = decisions(parent, data, "B", historical=historical)
    profile = root / "parent.npz"
    net, cfg = load_decoder(parent, root, BUILD)
    collect(net, parent_sha, splits()[0], int(cfg["context_length"])).save(profile)
    del net
    for arm in ("ordinary", "protected"):
        if sha(path) != pin or sha(parent) != parent_sha:
            raise ValueError("changed parent or trial")
        stage(
            arm,
            parent,
            rows,
            profile,
            None if arm == "ordinary" else (MODEL, data["model"]),
        )
    if sha(MODEL) != data["model"]:
        raise ValueError("original changed")


if __name__ == "__main__":
    if len(sys.argv) == 2:
        prepare(Path(sys.argv[1]))
    elif sys.argv[3:] in ([], ["--historical"]):
        fit(Path(sys.argv[1]), sys.argv[2], historical=bool(sys.argv[3:]))
    else:
        raise ValueError("unknown fitting mode")
