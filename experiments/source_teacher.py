"""One frozen, synthetic two-skill experiment. No release authority."""

import argparse
import hashlib
import json
import time
from pathlib import Path

from slie_cpp.evaluation.checkpoint import canonical
from slie_cpp.evaluation.engine import sha

from experiments.domain_trial import BUILD, HEADER, MODEL, ORIGINAL, tokenize, written

SOURCES = {
    "branch": """Fictional Python library. Use this definition.
def selva(left, right, flag):
    return right if flag else left

>>> print(selva('ink', 'sky', True))
sky
>>> print(selva('red', 'sun', False))
red

""",
    "case": """Fictional Python library. Use this definition.
def vitra(word, flag):
    return word.lower() if flag else word.upper()

>>> print(vitra('Hill', True))
hill
>>> print(vitra('Lake', False))
LAKE

""",
}


def example(skill, left, right, flag, other=False, variant=False):
    # Fixed Python functions only. No execution of supplied text.
    select = f"selva({left!r}, {right!r}, {flag})"
    if skill == "branch":
        call = select
        key = right if flag else left
    elif skill == "case":
        call = f"vitra({left!r}, {flag})"
        key = left.lower() if flag else left.upper()
    elif skill == "combined":
        call = f"vitra({select}, {other})"
        word = right if flag else left
        key = word.lower() if other else word.upper()
    else:
        raise ValueError("unknown skill")
    prompt = (
        f"What line does this Python code print?\nprint({call})\nOutput:"
        if variant
        else f">>> print({call})\n# Output:"
    )
    return {
        "skill": skill,
        "arguments": [left, right, flag, other, variant],
        "prompt": prompt,
        "answer": " " + key + "\n",
    }


def proof(row, passage):
    # Independent table implementation of the approved synthetic specifications.
    name = row["skill"]
    if (
        name not in SOURCES
        or passage != SOURCES[name]
        or row != example(name, *row["arguments"])
    ):
        return False
    left, right, flag, _, _ = row["arguments"]
    tables = {
        "branch": (left, right),
        "case": (
            left.translate(
                str.maketrans(
                    "abcdefghijklmnopqrstuvwxyz", "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
                )
            ),
            left.casefold(),
        ),
    }
    return row["answer"] == " " + tables[name][int(flag)] + "\n"


def protocol():
    splits = {
        "train": [],
        "paraphrase": [],
        "unseen": [],
        "combined": [],
        "retention": [],
    }
    for skill in SOURCES:
        for left, right in [
            ("Mint", "Pear"),
            ("Rust", "Gold"),
            ("Rose", "Clay"),
            ("Sand", "Snow"),
        ]:
            for flag in (False, True):
                for variant in (False, True):
                    splits["paraphrase" if variant else "train"].append(
                        example(skill, left, right, flag, variant=variant)
                    )
        for left, right in [("Lime", "Plum"), ("Rain", "Wind")]:
            for flag in (False, True):
                splits["unseen"].append(example(skill, left, right, flag))
    for left, right in [("Oak", "Elm"), ("Pine", "Ash")]:
        for flag in (False, True):
            for other in (False, True):
                splits["combined"].append(example("combined", left, right, flag, other))
    for domain, prompt, key in written():
        splits["retention"].append(
            {"skill": domain, "prompt": prompt, "answer": key + "\n"}
        )
    return {
        "scope": "synthetic-offline",
        "model": ORIGINAL,
        "header": HEADER,
        "sources": SOURCES,
        "splits": splits,
        "source_ids": {
            k: hashlib.sha256(v.encode()).hexdigest() for k, v in SOURCES.items()
        },
        "teacher": {
            "minimum_complete_fraction": 0.75,
            "minimum_new_per_flag_per_skill": 1,
            "contexts": ["plain", "header"],
            "schedules": ["batch", "serial"],
            "stop": "exact through newline",
            "criterion": "For every schedule and context, teacher correct on every token, student initially incorrect, summed teacher NLL lower.",
        },
        "student": {
            "order": ["branch", "case"],
            "comparison": "frozen parent, verified hard labels, context distillation",
            "criterion": "After each stage require new exact answers on both paraphrase and unseen inputs for that skill in both contexts. Zero previous exact losses across all splits, including prior skill and six-field retention. After both require new combinations in both contexts. Require cached header parity.",
            "retries": 0,
            "promotion": False,
        },
    }


def freeze(root):
    if sha(MODEL) != ORIGINAL:
        raise ValueError("unexpected model")
    data = protocol()
    data["expires"] = int(time.time()) + 86400
    root.mkdir()
    with (root / "protocol.json").open("xb") as f:
        f.write(canonical(data))
    print(sha(root / "protocol.json"), {k: len(v) for k, v in data["splits"].items()})


def coverage_report(data, diagnostics):
    stats = {}
    policy = data["teacher"]
    for skill in SOURCES:
        panel = [
            (r, d)
            for r, d in zip(data["splits"]["train"], diagnostics, strict=True)
            if r["skill"] == skill
        ]
        complete = sum(
            all(v["source"] for pair in d["contexts"].values() for v in pair)
            for _, d in panel
        )
        coverage = [
            sum(r["arguments"][2] == flag and d["eligible"] for r, d in panel)
            for flag in (False, True)
        ]
        stats[skill] = {
            "complete": complete,
            "count": len(panel),
            "eligible_by_flag": coverage,
            "pass": complete >= len(panel) * policy["minimum_complete_fraction"]
            and min(coverage) >= policy["minimum_new_per_flag_per_skill"],
        }
    return stats


def accepts(data, diagnostics):
    return all(s["pass"] for s in coverage_report(data, diagnostics).values())


def measure(root, approval):
    from slie_cpp.context_distillation import compare

    path = root / "protocol.json"
    data = json.loads(path.read_bytes())
    if {k: v for k, v in data.items() if k != "expires"} != protocol() or sha(
        path
    ) != approval:
        raise PermissionError("protocol changed")
    with (root / "attempt").open("x") as f:
        f.write(approval)
    diagnostics, targets = compare(
        data,
        MODEL,
        BUILD,
        scope="synthetic-offline",
        approved=approval,
        tokenize=tokenize,
        verify=proof,
        admit=lambda diagnostics: accepts(data, diagnostics),
        authorize=lambda scope, pin: scope == "synthetic-offline" and sha(path) == pin,
    )
    stats = coverage_report(data, diagnostics)
    passed = all(s["pass"] for s in stats.values())
    report = {
        "protocol": approval,
        "skills": stats,
        "passed": passed,
        "diagnostics": diagnostics,
        "admitted_contexts": len(targets),
    }
    with (root / "report.json").open("xb") as f:
        f.write(canonical(report))
    print(stats, passed, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=["freeze", "measure"])
    parser.add_argument("root", type=Path)
    parser.add_argument("--approval")
    args = parser.parse_args()
    if args.action == "freeze":
        freeze(args.root)
    else:
        measure(args.root, args.approval)
