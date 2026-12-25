"""Cover all fourteen verified completions with sixty replay positions."""

import json
import subprocess
import sys
from hashlib import sha256
from pathlib import Path
from time import monotonic

import operation_fit as prior
from operation_fit import base, check, r

ROOT = Path("runs/operation-fit-01")
WINDOWS = {6: (2, 4), 8: (3, 7), 5: (2, 5)}


def window(row, start, end):
    """One-based decisions, inclusive. Decision one uses the last prompt ID."""
    tag, n, *ids = row.split()
    prompt = int(n)
    check(
        tag == b"keep-fp32"
        and 1 <= prompt <= len(ids)
        and 1 <= start <= end <= len(ids) - prompt + 1,
        "invalid replay window",
    )
    return (
        b" ".join([tag, str(prompt + start - 1).encode(), *ids[: prompt + end - 1]])
        + b"\n"
    )


def compact(digit, guarded):
    a, b = [v.splitlines(keepends=True) for v in (digit, guarded)]
    check(
        len(a) == 72
        and len(b) == 74
        and b[:4] == [a[i] for i in (0, 2, 4, 6)]
        and a[8:] == b[10:]
        and all(x.startswith(b"fit ") for x in a[8:]),
        "matched controls",
    )
    full = a[:8] + b[4:10]
    check(len(set(full)) == 14, "duplicate replay")
    lengths = [len(x.split()) - 1 - int(x.split()[1]) for x in full]
    check(lengths == [6] * 2 + [8] * 6 + [5] * 6, "unexpected token boundaries")
    short = [window(x, *WINDOWS[n]) for x, n in zip(full, lengths, strict=True)]
    body = b"".join(short + a[8:])
    check(
        len(body) <= 1 << 20
        and sum(len(x.split()) - 1 - int(x.split()[1]) for x in short) == 60,
        "budget",
    )
    return body


def reserved():
    for name in ("sample_every", "take_stride"):
        for mode, action in (("head", "Retain the first"), ("drop", "Skip the first")):
            for step in range(2, 10):
                yield [
                    mode,
                    step,
                    "samples",
                    "num",
                    f"def {name}(samples, num):\n    # {action} num values from samples. "
                    f"Use list slicing to take offsets 0, {step}, {2 * step}, ... of this intermediate list.\n"
                    f"    # Assume 0 <= num <= len(samples).\n    return",
                ]


def run(out, train):
    recipe, control, guarded = prior.setup()
    check(recipe == r.read(ROOT / "plan.json"), "guard drift")
    base.validate(
        ROOT / "guarded.slie",
        r.read(ROOT / "guarded.json")["info"],
        guarded,
        control,
        "digit",
    )
    matched, bodies = base.setup()
    check(control == matched, "digit drift")
    body = compact(bodies["digit"], guarded)
    files = [
        __file__,
        ROOT / "plan.json",
        prior.__file__,
        ROOT / "guarded.slie",
        base.TRAINER,
        r.MODEL,
    ]
    spec = dict(
        inputs={str(p): r.t.digest(p) for p in files},
        tests=list(reserved()),
        windows={str(k): list(v) for k, v in WINDOWS.items()},
        recipe=sha256(body).hexdigest(),
        criterion="new head gain and positive drop control per reserved template, no losses anywhere per format",
    )
    path = out / "compact.slie"
    if train:
        out.mkdir(mode=0o700, exist_ok=False)
        (out / "plan.json").write_text(json.dumps(spec))
        start = monotonic()
        raw = subprocess.check_output(
            [
                base.TRAINER,
                r.MODEL,
                path,
                "--seed",
                "101",
                *base.FLAGS,
                "--parent",
                base.PARENT,
            ],
            input=body,
            timeout=900,
        )
        info = dict(x.split("\t") for x in raw.decode().splitlines())
        (out / "compact.json").write_text(
            json.dumps(dict(seconds=monotonic() - start, info=info))
        )
    check(spec == r.read(out / "plan.json"), "plan drift")
    record = r.read(out / "compact.json")
    base.validate(path, record["info"], body, control, "digit")
    print(record, file=sys.stderr, flush=True)
    return spec


if __name__ == "__main__":
    check(sys.argv[1] in ("fit", "audit"), "mode")
    run(Path(sys.argv[2]), sys.argv[1] == "fit")
