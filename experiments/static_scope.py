"""Native pre-fit check of the coefficients of a static rank-one FFN edit."""

import json
import re
import subprocess
import sys
from pathlib import Path

import numpy as np
from slie_cpp.evaluation.engine import sha
from slie_cpp.sequence_targets import pieces
from slie_cpp.subject_states import endpoint

from experiments.ancestor_trial import HEADER, tokenize
from experiments.profile_trial import BUILD, MODEL
from experiments.subject_state_report import report

NAMES = ["QAVEN", "GAVEN", "XAVEN", "TAVEN"]
FORMS = [
    "Fictional locker numbers\n{}: ",
    "Give the locker number for this fictional label.\n{}\nNumber: ",
    "Which locker was assigned to the following label?\n{}\nAnswer: ",
]
CONTROLS = [
    "def last_item(values):\n    return values[",
    "Translate water into French.\nAnswer:",
    "The atomic number of oxygen is",
    "Print the word TEN in lowercase.\n",
]


def direction(anchor, guards):
    """Minimum norm key with unit anchor response and zero guard responses."""
    a, g = (np.asarray(v, dtype=np.float64) for v in (anchor, guards))
    if a.ndim != 1 or g.ndim != 2 or not g.size or g.shape[1] != a.size:
        raise ValueError("invalid constraints")
    if not np.isfinite(g).all() or not np.isfinite(a).all():
        raise ValueError("nonfinite constraints")
    residual = a - np.linalg.lstsq(g.T, a, rcond=1e-10)[0] @ g
    scale = residual @ a
    if scale <= 1e-10 * (a @ a):
        raise ValueError("no independent key")
    key = residual / scale
    if not np.allclose(g @ key, 0, atol=1e-7) or not np.isclose(a @ key, 1):
        raise ValueError("unstable key")
    return key


def decide(rows):
    target = [r["response"] for r in rows if r["role"] == "transfer"]
    other = [abs(r["response"]) for r in rows if r["role"] == "control"]
    if not target or not other or not np.isfinite(target + other).all():
        raise ValueError("incomplete scope")
    return {
        "weakest": min(target),
        "strongest_control": max(other),
        "passed": min(target) > max(other) + 1e-6,
    }


def run(root, profile):
    selected = report(profile)["selection"]
    match = re.fullmatch(r"blk\.(\d+)\.activation", selected)
    spec = json.loads((profile / "protocol.json").read_text())
    if not match or spec["model"] != sha(MODEL):
        raise ValueError("incompatible profile")
    if set(NAMES).intersection(
        n for groups in spec["names"].values() for g in groups for n in g
    ):
        raise ValueError("overlapping names")
    cases = [
        (h, f, n, htext + pattern.format(n))
        for h, htext in enumerate(["", HEADER])
        for f, pattern in enumerate(FORMS)
        for n in NAMES
    ]
    cases += [
        (h, i, "", prefix + text)
        for h, prefix in enumerate(["", HEADER])
        for i, text in enumerate(CONTROLS)
    ]
    ids = tokenize([c[-1] for c in cases])
    table = {
        t: b
        for t, (stop, b) in pieces(
            MODEL, BUILD, {t for seq in ids for t in seq}
        ).items()
        if not stop
    }
    ends = [
        endpoint(text.encode(), n.encode(), seq, table) if n else None
        for (_, _, n, text), seq in zip(cases, ids, strict=True)
    ]
    if len({seq[i] for seq, i in zip(ids, ends) if i is not None}) != 1:
        raise ValueError("unmatched terminal token")
    root.mkdir(parents=True, exist_ok=False)
    probe = BUILD / "slie-logit-probe"
    protocol = {
        "model": spec["model"],
        "selected": selected,
        "selection": sha(profile / "selection.json"),
        "probe": sha(probe),
        "cases": cases,
        "tokens": ids,
        "ends": ends,
        "rule": "Unit response on first plain name end. Null all rows of second plain name prompt. Require every other target endpoint signed response to exceed every absolute off-target response by >1e-6. Otherwise stop before fitting.",
        "release": "Locker 7. Require new correct reworded answers in each context after restart, no lost controls, and independent release gates.",
    }
    (root / "protocol.json").write_text(json.dumps(protocol, indent=2))
    raw = subprocess.check_output(
        [probe, MODEL, match[1]],
        input="".join(" ".join(map(str, s)) + "\n" for s in ids).encode(),
    )
    matrix = np.frombuffer(raw, dtype="<f4").reshape(sum(map(len, ids)), -1)
    states = np.split(matrix, np.cumsum(list(map(len, ids)))[:-1])
    key = direction(states[0][ends[0]], states[1])
    rows = []
    for i, ((h, f, n, _), z, end) in enumerate(zip(cases, states, ends, strict=True)):
        for pos, value in enumerate(z @ key):
            role = (
                ("anchor" if i == 0 else "transfer")
                if n == NAMES[0] and pos == end
                else "control"
            )
            rows.append(
                {
                    "case": i,
                    "header": h,
                    "form": f,
                    "name": n,
                    "pos": pos,
                    "role": role,
                    "response": float(value),
                }
            )
    result = decide(rows)
    (root / "rows.json").write_text(json.dumps(rows))
    (root / "result.json").write_text(json.dumps(result, indent=2))
    print(result)


if __name__ == "__main__":
    run(Path(sys.argv[1]), Path(sys.argv[2]))
