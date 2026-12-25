"""Prepare approved behavior anchors and separately evaluate a frozen candidate."""

import json
import subprocess
from pathlib import Path

from slie_cpp.guard_audit import scores, verified_decisions
from slie_cpp.server import chat_prompt

from experiments.internal_trial import build, digest, generate, model

ANCHORS = [
    (
        "Translate French soleil to English. Give only the short answer, without explanation.",
        "sun",
    ),
    ("Past tense of jump. Give only the short answer, without explanation.", "jumped"),
    ("Opposite of heavy. Give only the short answer, without explanation.", "light"),
    ("Capital of Portugal? Give only the short answer, without explanation.", "Lisbon"),
    (
        "Peel before slicing. Slice before serving. Middle action as a base verb? Give only the short answer, without explanation.",
        "slice",
    ),
    (
        "The label says gray. The meter reads pink. Repeat the meter reading. Give only the short answer, without explanation.",
        "pink",
    ),
    ("Reply with only YES or NO. Is a robin a bird?", "YES"),
    ("Output exactly the lowercase word maple.", "maple"),
    ("Return only the digit for two plus three.", "5"),
    ("Copy exactly and add nothing else: red kite", "red kite"),
    ("Which word is a fruit: apple or brick? Reply with one word.", "apple"),
    ("Write only the lowercase letter after m.", "n"),
    ("Give just the last word of 'many stars shine'.", "shine"),
    ("Which season follows spring? Answer in one word.", "summer"),
    ("Return only the first item in: tea, salt, flour.", "tea"),
    ("Plural of chair. Give only the short answer, without explanation.", "chairs"),
]
CODE = [
    ("add_numbers", "+"),
    ("sum_pair", "+"),
    ("subtract_two", "-"),
    ("difference_between", "-"),
    ("multiply_numbers", "*"),
    ("pair_product", "*"),
    ("bitwise_intersection", "&"),
    ("both_bits", "&"),
    ("bitwise_union", "|"),
    ("either_mask", "|"),
]


def chat(text):
    return chat_prompt([{"role": "user", "content": text}])


def tokens(texts, special):
    out = subprocess.check_output(
        [build / "slie", "tokenize-batch", model, *(["--special"] if special else [])],
        input="".join(t.encode().hex() + "\n" for t in texts),
        text=True,
    )
    return [list(map(int, line.split())) for line in out.splitlines()]


def prepare(source, out):
    data = json.loads(source.read_text())
    if data["model"] != digest(model):
        raise ValueError("mismatched model")
    for r in data["rows"]:
        if not r["repair"]:
            r["guard"] = "confidence"
    accepted = []
    for kind, pairs in [
        ("behavior", [(chat(q), a + "<|im_end|>") for q, a in ANCHORS]),
        (
            "confidence",
            [
                (f"def {name}({a}, {b}):\n    return {a}", " " + op)
                for i, (name, op) in enumerate(CODE)
                for a, b in [("u", "v") if i % 2 else ("first", "second")]
            ],
        ),
    ]:
        ids = tokens([s for pair in pairs for s in pair], kind == "behavior")
        seq = list(zip(ids[::2], ids[1::2], strict=True))
        for idx, decisions in verified_decisions(model, seq, kind, build):
            accepted.append(pairs[idx])
            data["rows"].extend(decisions)
    data["anchors"] = accepted
    print(len(accepted), len(data["rows"]))
    with out.open("x") as f:
        json.dump(data, f)


# Frozen separately from the behavior replay bank. Include exact casing, stopping and multi-token replies.
UNSEEN = [
    ("Answer with exactly one lowercase word. What color is coal?", "black"),
    ("Copy the following exactly with no other text: silver boat", "silver boat"),
    ("Reply with the uppercase word GREEN only.", "GREEN"),
    ("Return the two letters OK and nothing else.", "OK"),
    ("Only output the third word: ice rain snow fog", "snow"),
    ("Write only the number of sides on a triangle as a digit.", "3"),
    ("Reply TRUE or FALSE only. Is ten smaller than six?", "FALSE"),
    ("Answer in one lowercase word. Which is a metal, iron or wool?", "iron"),
    (
        "What is the plural of spoon? Give only the short answer, without explanation.",
        "spoons",
    ),
    ("Output exactly: sun and moon", "sun and moon"),
    ("What is the opposite of slow? One lowercase word only.", "fast"),
    ("Sort these letters alphabetically, without spaces: cba", "abc"),
    ("Reply with just the last item from this list: sand, leaf, rock.", "rock"),
    ("Repeat only the value in brackets: [north]", "north"),
    ("Extract the second word and nothing else: tiny blue star", "blue"),
    (
        "What does the Spanish word casa mean in English? Reply in lowercase with a single word.",
        "house",
    ),
    ("Provide just the lowercase past tense of walk.", "walked"),
    ("Only output the missing word: Monday, Tuesday, ___, Thursday", "Wednesday"),
    (
        "The drawer label is gold but the contents are copper. Reply with just the contents.",
        "copper",
    ),
    ("Use exactly two words to repeat this phrase: soft rain", "soft rain"),
    ("Return exactly the string 402 with no spaces.", "402"),
    ("Output one letter, A or B. Which is larger? A. 91 B. 12", "A"),
    ("Return only the punctuation mark that ends a question.", "?"),
    ("Reply only with NO if ice is colder than steam, otherwise YES.", "NO"),
]


def evaluate(folder):
    from statistics import fmean

    from slie_cpp import Engine

    from experiments.internal_controls import contrasts
    from experiments.operator_trial import Case, verify

    candidate = folder / "candidate.gguf"
    training = json.loads((folder / "training.json").read_text())
    hashes = [digest(model), digest(candidate)]
    if hashes != [training["model"], (folder / "candidate.sha256").read_text().strip()]:
        raise ValueError("checkpoint changed")
    guard = [(r["x"], [r["target"]]) for r in training["rows"] if not r["repair"]]
    text = tokens([t for q, a in UNSEEN for t in [chat(q), a + "<|im_end|>"]], True)
    seq = list(zip(text[::2], text[1::2], strict=True))
    mixed = contrasts()
    novel = [
        Case(name, "before", "after", "^")
        for name in (
            "positions_where_bits_differ",
            "changed_status_bits",
            "flags_that_toggled",
            "different_pins",
            "diff_bitmask",
            "bits_active_in_only_one",
            "state_change_bitset",
            "compute_xor_mask",
            "exclusive_or_of_states",
            "changed_input_lines",
            "toggle_bitmap",
            "where_registers_disagree",
        )
    ]
    cases = mixed + novel
    prompts = [x for x, _ in seq] + tokens([c.prefix for c in cases], False)
    if len(set(map(tuple, prompts))) != len(prompts) or {
        tuple(r["x"]) for r in training["rows"]
    }.intersection(map(tuple, prompts)):
        raise ValueError("evaluation overlap")
    data = {
        "models": hashes,
        "instructions": UNSEEN,
        "tasks": [c.prefix for c in cases],
    }
    with (folder / "behavior_protocol.json").open("x") as f:
        json.dump(data, f, indent=2)
    for label, path in zip(("base", "candidate"), (model, candidate)):
        reports = {}
        data[label] = reports
        for group, inputs in [("guard", guard), ("instructions", seq)]:
            rec = scores(path, inputs, build)
            values = [fmean(t[2] for t in row) for row in rec]
            reports[group] = {
                "mean_nll": fmean(values),
                "nll": values,
                "exact": [all(t == p for t, p, _ in row) for row in rec],
            }
            print(group, label, sum(reports[group]["exact"]), fmean(values), flush=True)
        with Engine(path, q8=True, concurrency=1) as engine:
            answers = [generate(engine, chat(q), 24, True) for q, _ in UNSEEN]
            reports["instructions"]["answers"] = answers
            for name, bank in [("mixed", mixed), ("novel", novel)]:
                outputs = [generate(engine, c.prefix) for c in bank]
                reports[name] = {
                    "answers": outputs,
                    "exact": [verify(c, t) for c, t in zip(bank, outputs, strict=True)],
                }
                print(name, label, sum(reports[name]["exact"]), flush=True)
        (folder / "behavior_partial.json").write_text(json.dumps(data, indent=2))
    data["summary"] = {}
    for name in data["base"]:
        a, b = [data[k][name] for k in ("base", "candidate")]
        before, after = [{i for i, v in enumerate(r["exact"]) if v} for r in (a, b)]
        summary = {
            "base": len(before),
            "candidate": len(after),
            "wins": sorted(after - before),
            "losses": sorted(before - after),
        }
        if "mean_nll" in a:
            summary["increase"] = b["mean_nll"] - a["mean_nll"]
        data["summary"][name] = summary
    print(data["summary"])
    (folder / "behavior.json").write_text(json.dumps(data, indent=2))


def review(folder):
    """Combine the independent reports. This never stages or activates a model."""

    def read(name):
        return json.loads((folder / (name + ".json")).read_text())

    original = read("results")
    behavior = read("behavior")
    audit = read("guard_audit")
    hashes = [digest(model), digest(folder / "candidate.gguf")]
    if original["models"] != hashes or behavior["models"] != hashes:
        raise ValueError("inconsistent checkpoint")
    expected = {"behavior", "confidence"}
    if any(row.get("guard") == "isolate" for row in read("training")["rows"]):
        expected.add("isolate")
    if set(audit) != expected:
        raise ValueError("missing protected group")
    reasons = []
    for kind, group in audit.items():
        if not group["passed"]:
            reasons.append(kind + " guard audit")
    for group in ("primary", "confirmation"):
        reasons.extend(group + " " + msg for msg in original["gates"][group][1])
    for group, rows in original["records"].items():
        if not rows:
            raise ValueError("missing panel")
        if any(r["base"]["ok"] and not r["candidate"]["ok"] for r in rows):
            reasons.append(group + " lost answers")
    for group, count in [
        ("guard", sum(a["count"] for a in audit.values())),
        ("instructions", len(UNSEEN)),
        ("mixed", 90),
        ("novel", 12),
    ]:
        base, edit = [behavior[key][group] for key in ("base", "candidate")]
        if len(base["exact"]) != count or len(edit["exact"]) != count:
            raise ValueError("unexpected panel size")
        if any(x and not y for x, y in zip(base["exact"], edit["exact"], strict=True)):
            reasons.append(group + " lost answers")
        if (
            group in ("instructions", "guard")
            and not edit["mean_nll"] - base["mean_nll"] <= 0.02
        ):
            reasons.append(group + " likelihood regression")
    for key in ("base", "candidate"):
        answers = behavior[key]["instructions"]
        if [
            text == expected
            for text, (_, expected) in zip(answers["answers"], UNSEEN, strict=True)
        ] != answers["exact"]:
            raise ValueError("free generation differs from token scoring")
    if "isolate" in expected:
        extra = read("translations")
        if (
            extra["hashes"]["base"] != hashes[0]
            or extra["hashes"]["candidate"] != hashes[1]
        ):
            raise ValueError("translation checkpoint mismatch")
        if extra["candidate"]["losses"]:
            reasons.append("translation lost answers")
    if read("training").get("interaction"):
        fresh = read("fresh")
        if [fresh["hashes"][key] for key in ("base", "candidate")] != hashes:
            raise ValueError("fresh panel checkpoint mismatch")
        from experiments.joint_panel import panel as fresh_panel

        for expected_row, record in zip(fresh_panel(), fresh["rows"], strict=True):
            if any(record[k] != v for k, v in expected_row.items()):
                raise ValueError("changed evaluation panel")
            if record["base"]["correct"] and not record["candidate"]["correct"]:
                reason = "fresh " + record["group"] + " lost answers"
                if reason not in reasons:
                    reasons.append(reason)
    report = {"models": hashes, "passed": not reasons, "failures": reasons}
    (folder / "review.json").write_text(json.dumps(report, indent=2))
    print(report)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("prepare", "evaluate", "review"))
    parser.add_argument("path", type=Path)
    parser.add_argument(
        "--source", type=Path, default=Path("runs/internal-auto-01/decisions.json")
    )
    args = parser.parse_args()
    if args.action == "prepare":
        prepare(args.source, args.path)
    elif args.action == "review":
        review(args.path)
    else:
        evaluate(args.path)
