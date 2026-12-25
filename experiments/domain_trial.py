"""Written retention on disjoint synthetic prompts. No training or release."""

import json
import sys
import time
from datetime import date
from pathlib import Path

from slie_cpp.checkpoint_worker import check_manifest
from slie_cpp.evaluation.checkpoint import Assessment, Completion, canonical
from slie_cpp.evaluation.engine import sha
from slie_cpp.evaluation.reliability import Separation
from slie_cpp.review import IndependentReview
from slie_cpp.sequence_targets import pieces

from experiments.ancestor_trial import HEADER, tokenize
from experiments.checkpoint_panel import panels
from experiments.operator_trial import verify
from experiments.profile_trial import BANK, BUILD, MODEL, splits
from experiments.shadow_trial import freeze as shadow

ROOT = Path("runs/joint-01/run")
ORIGINAL = "1d9614638d18024d0fbb36575a15f1302a3adf044df10345688ec4f6e1c4ff32"
CANDIDATE = "783b4639bb30ce21737442feac4e757285bde60e2da944ff225dc311a7957466"


def written():
    # Independently check fixed keys using standard library operations.
    tasks = []

    def add(domain, example, question, key, verified):
        if str(verified) != key:
            raise ValueError(f"bad {domain} answer key")
        tasks.append((domain, example + "\n" + question, " " + key))

    for value, key in [
        ("2024-01-01", "Monday"),
        ("2000-01-01", "Saturday"),
        ("2020-02-29", "Saturday"),
        ("2025-07-04", "Friday"),
        ("2023-12-31", "Sunday"),
    ]:
        day = date.fromisoformat(value)
        add(
            "calendar",
            "Day of the week for 2022-01-02: Sunday",
            f"Day of the week for {value}:",
            key,
            (
                "Monday",
                "Tuesday",
                "Wednesday",
                "Thursday",
                "Friday",
                "Saturday",
                "Sunday",
            )[day.weekday()],
        )
    for words, key in [
        ("pine fog amber", "fog"),
        ("river flat sky", "flat"),
        ("orange dune hill", "dune"),
        ("kite bird reeds", "bird"),
        ("warm gold snow", "gold"),
    ]:
        add(
            "reading",
            "Second word of 'sand white rose': white",
            f"Second word of '{words}':",
            key,
            words.split()[1],
        )
    for n, key in [
        (3, "3000"),
        (8, "8000"),
        (12, "12000"),
        (25, "25000"),
        (41, "41000"),
    ]:
        add(
            "units",
            "2 kilometers in meters: 2000",
            f"{n} kilometers in meters:",
            key,
            n * 1000,
        )
    for i, j, key in [
        (21, 8, "13"),
        (44, 6, "38"),
        (82, 16, "66"),
        (70, 12, "58"),
        (55, 34, "21"),
    ]:
        add("arithmetic", "16 - 7 = 9", f"{i} - {j} =", key, i - j)
    for x, y, key in [
        (True, False, "False"),
        (False, True, "False"),
        (True, True, "True"),
        (False, False, "True"),
        (13, 13, "True"),
    ]:
        add(
            "logic",
            "Boolean equality: 7 == 2 -> False",
            f"Boolean equality: {x} == {y} ->",
            key,
            x == y,
        )
    for expr, key, result in [
        ("len('penguin')", "7", len("penguin")),
        ("sum([4, 5, 6])", "15", sum([4, 5, 6])),
        ("min(7, 3, 9)", "3", min(7, 3, 9)),
        ("abs(-17)", "17", abs(-17)),
        ("max(2, 8, 4)", "8", max(2, 8, 4)),
    ]:
        add("python", ">>> len('desk')\n4", ">>> " + expr + "\n# Output:", key, result)
    return tasks


def freeze():
    candidate = ROOT / "candidate.gguf"
    train = json.loads((ROOT / "training.json").read_bytes())
    if (
        sha(MODEL) != ORIGINAL
        or sha(candidate) != CANDIDATE
        or train["model"] != ORIGINAL
    ):
        raise ValueError("wrong models")
    rows = train["rows"]
    text = [pattern.format(word=w) for _, pattern, words in BANK for w in words.split()]
    for folder in ("public-01", "reliability-01"):
        text.extend(
            c["prompt"]
            for c in json.loads((Path("runs") / folder / "panel.json").read_bytes())[
                "cases"
            ]
        )
    profile = [x for group in splits() for x in group]
    guard = Separation(text, profile + [r["x"] for r in rows])
    data = {}
    for k, cases in panels().items():
        if k == "retention":
            data[k] = written()
        else:
            data[k] = []
            for c in cases:
                if not verify(c, " " + c.target):
                    raise ValueError("invalid operator")
                data[k].append(("coding", c.prefix, " " + c.target + " " + c.right))
    all_cases = [case for group in data.values() for case in group]
    codes = tokenize([s for _, p, a in all_cases for s in (p, p + a)])
    targets = []
    for x, y in zip(codes[::2], codes[1::2], strict=True):
        if y[: len(x)] != x or len(y) == len(x):
            raise ValueError("answer changed token boundary")
        targets.append(y[len(x)])
    table = pieces(MODEL, BUILD, set(targets))
    groups = {}
    offset = 0
    for k, group in data.items():
        groups[k] = []
        for _, p, _ in group:
            t = targets[offset]
            groups[k].append((p, t, table[t][1]))
            offset += 1
    panel = Assessment.freeze(
        MODEL,
        BUILD,
        HEADER,
        groups,
        completion=Completion(tuple(a.encode() for _, _, a in all_cases), 8, "line"),
        retention_domains=tuple(d for d, _, _ in data["retention"]),
    )
    panel.check_repairs(rows)
    check_manifest(panel.manifest, rows, profile)
    for i, ((name, _, _), prompt) in enumerate(
        zip(panel.targets, panel.bank.prompts, strict=True)
    ):
        if name != "repair":
            for tag, start, prefix in (
                ("plain", 1, ""),
                ("catalog", len(all_cases) + 1, HEADER),
            ):
                guard.check(
                    {"prompt": prefix + prompt, "id": f"{tag}-{i}"},
                    panel.encoded[start + i],
                )
    extra = shadow(MODEL, ORIGINAL)
    extra.separate(panel.encoded[1:])
    return (
        panel,
        extra,
        {
            "training": len(rows),
            "profile": len(profile),
            "excluded_text": len(text),
            "checked_nonrepair": len(guard.seen),
            "domains": panel.retention_domains,
        },
    )


def run(out):
    panel, extra, checks = freeze()
    out.mkdir(parents=True)
    (out / "manifest.json").write_bytes(panel.manifest)
    (out / "checks.json").write_bytes(canonical(checks))
    print("frozen", sha(out / "manifest.json"), flush=True)
    candidate = ROOT / "candidate.gguf"
    baseline = (MODEL, ORIGINAL)
    measured = panel.measure(BUILD, baseline, (candidate, CANDIDATE))
    snapshot = canonical(measured)
    (out / "measurement.json").write_bytes(snapshot)
    print("measured", measured["passed"], flush=True)

    def refuse(request):
        return None

    reviewer = IndependentReview(
        assessment=panel,
        shadow=extra,
        manifest=panel.manifest,
        build=BUILD,
        parent=ORIGINAL,
        scope="synthetic",
        generation=1,
        expires=int(time.time()) + 3600,
        authorize=lambda: True,
        approve=refuse,
    )
    reviewed, evidence = reviewer.replay(MODEL, candidate, 1, expected=snapshot)
    if evidence is not None or any(reviewed[k] != v for k, v in measured.items()):
        raise ValueError("unexpected review")
    (out / "review.json").write_bytes(canonical(reviewed))
    print("independent replay matched", flush=True)
    readiness = panel.readiness(BUILD, baseline)
    for level, modes in readiness["retention_domains"].items():
        for role, contexts in modes.items():
            for mode, fields in contexts.items():
                for field, counts in fields.items():
                    observed = measured["retention_domains"][level][role][mode][field]
                    if any(observed[k] != v for k, v in counts.items()):
                        raise ValueError("baseline drift")
    (out / "readiness.json").write_bytes(canonical(readiness))
    print("readiness matched", flush=True)


if __name__ == "__main__":
    run(Path(sys.argv[1]))
