"""One read-only selection with independent subjects and explicit role reversals."""

import json
import time
from pathlib import Path

import numpy as np
from slie_cpp.acquisition_bank import separate_roots
from slie_cpp.deployment import Deployment
from slie_cpp.fact_learning import approve_many, withdraw
from slie_cpp.fact_variants import _authorize, _bind, questions
from slie_cpp.input_span import protected_inputs, subject_response
from slie_cpp.knowledge import Observation

from experiments.input_span import (
    BUILD,
    HEADER,
    MODEL,
    QWEN,
    Engine,
    sha,
    tokenize,
    trace,
)

OUT = Path("runs/variant-transfer-04")
SCOPE = "synthetic-roles"
BUDGET = 126976
FLOOR = 0.10
FORMS = {
    "selection": ("lookup", "lookup_first", "request", "request_last"),
    "confirmation": ("lookup", "lookup_first", "field", "field_last"),
}
REGISTRY = {
    "selection": {
        "NORMERE": (2, "xx"),
        "VESMON": (5, "xxxxx"),
        "TULDEN": (8, "xxxxxxxx"),
    },
    "confirmation": {
        "ORVANE": (3, "xxx"),
        "LENDAL": (6, "xxxxxx"),
        "HARSEN": (9, "xxxxxxxxx"),
    },
}


def save(name, record):
    with (OUT / name).open("x") as f:
        json.dump(record, f, allow_nan=False, indent=2)


def choices(layout):
    candidates = {}
    for node in layout.computation_graph().nodes:
        if node.family:
            key = node.tensors[0]
            w, h = layout.tensors[key].shape[:2]
            cost = 2 * 3 * (w + h)
            if cost <= BUDGET and min(w, h) >= 6:
                candidates.setdefault(node.inputs[0], []).append((cost, key))
    return {k: c for c, k in map(min, candidates.values())}


def freeze(d, layout):
    now = time.time()
    revisions = {
        k: d.update_constant(
            k,
            0,
            (
                Observation("ledger", v, now - 1, now + 1800),
                Observation("marks", len(m), now - 1, now + 1800),
            ),
            scope=SCOPE,
            approved=True,
        )
        for facts in REGISTRY.values()
        for k, (v, m) in facts.items()
    }
    rows = [
        (revisions[name], text)
        for stage, forms in FORMS.items()
        for form in forms
        for name, text in questions(tuple(REGISTRY[stage]), HEADER, form=form)
    ]
    grants = approve_many(
        d,
        MODEL,
        BUILD,
        tuple(rows),
        scope=SCOPE,
        parent=QWEN,
        max_tokens=4,
        public=True,
        immutable=True,
        redacted=True,
        weight_consent=True,
    )
    guards = tuple(
        map(
            tuple,
            tokenize(
                [
                    "def merge_rows(first, second):\n    return first + second",
                    HEADER + "Translate into French: the bell rings",
                ]
            ),
        )
    )
    held = tuple(
        map(
            tuple,
            tokenize(
                [
                    "A separate evaluation item about seasons",
                    HEADER + "A separate evaluation item about seasons",
                ]
            ),
        )
    )
    separate_roots(guards, held)
    panels = {}
    reserved = guards + held
    it = iter(grants)
    for stage, forms in FORMS.items():
        panels[stage] = []
        for form in forms:
            group = tuple(next(it) for _ in range(12))
            roots, n = _bind(group, HEADER, reserved, form=form)
            if n != 3:
                raise ValueError("unbalanced subjects")
            panels[stage].append(roots)
            reserved += roots
    spec = {
        "parent": QWEN,
        "forms": FORMS,
        "registry": REGISTRY,
        "panels": panels,
        "guards": guards,
        "reserved": held,
        "budget": BUDGET,
        "costs": choices(layout),
        "minimum": FLOOR,
        "rule": "First two forms are anchors. Rank by minimum signed subject gap on all 24 probe prompts, then storage, then key. Require gap >= 0.10, guard and anchor errors <1e-9 and serial replication within 1e-9. Apply same conditions to exactly one selected source on fresh confirmation bindings. No second choice, output fitting or deployment.",
    }
    protocol = OUT / "protocol.json"
    if protocol.exists():
        if (
            protocol.read_text() != json.dumps(spec, allow_nan=False, indent=2)
            or (OUT / "selection.json").exists()
        ):
            raise PermissionError("changed or already scored protocol")
    else:
        save("protocol.json", spec)
    return spec, grants


def measure(g, x, z, fixed=None):
    if fixed is None:
        high, low, _ = protected_inputs(g, x.reshape(-1, 3, x.shape[1]))
    else:
        high, low = fixed
    values, gaps = subject_response(high, low, z, 3)
    anchor, _ = subject_response(high, low, x, 3)
    return {
        "minimum": float(gaps.min()),
        "threshold_hits": int((gaps >= FLOOR).sum()),
        "guard": float(abs(g.astype(float) @ (high.astype(float) + low).T).max()),
        "anchor": float(abs(anchor - np.tile(np.eye(3), (len(x) // 3, 1))).max()),
        "matrix": values.tolist(),
        "gaps": gaps.tolist(),
    }, (high, low)


def eligible(report):
    return (
        "minimum" in report
        and report["minimum"] >= FLOOR
        and max(report["guard"], report["anchor"]) < 1e-9
    )


def decide(spec, read):
    selected = None
    result = {"passed": False, "protocol": sha(OUT / "protocol.json")}
    for stage in FORMS:
        keys = [selected] if selected else list(spec["costs"])

        def collect(mode, keys, stage=stage):
            g = read(mode, keys, spec["guards"], False)
            sets = [
                read(mode, keys, group[i : i + 3], True)
                for group in spec["panels"][stage]
                for i in range(0, 12, 3)
            ]
            return {
                k: (
                    g[k],
                    np.vstack([s[k] for s in sets[:8]]),
                    np.vstack([s[k] for s in sets[8:]]),
                )
                for k in keys
            }

        reports = {}
        directions = {}
        for k, args in collect("batch", keys).items():
            try:
                reports[k], directions[k] = measure(*args)
            except (ValueError, ArithmeticError) as exc:
                reports[k] = {"refused": str(exc)}
        choices = [k for k in keys if "minimum" in reports[k]]
        selected = min(
            choices,
            key=lambda k: (-reports[k]["minimum"], spec["costs"][k], k),
            default=None,
        )
        save(stage + ".json", {"key": selected, "reports": reports})
        result[stage] = {"key": selected, "digest": sha(OUT / (stage + ".json"))}
        print(stage, selected, reports.get(selected, {}).get("minimum"), flush=True)
        if selected is None or not eligible(reports[selected]):
            return result
        serial, _ = measure(
            *collect("serial", [selected])[selected], fixed=directions[selected]
        )
        delta = float(
            abs(np.array(serial["matrix"]) - reports[selected]["matrix"]).max()
        )
        result[stage].update(serial=serial, schedule_error=delta)
        if not eligible(serial) or delta >= 1e-9:
            return result
    result["passed"] = True
    return result


def run():
    if sha(MODEL) != QWEN or set(REGISTRY["selection"]) & set(REGISTRY["confirmation"]):
        raise PermissionError("invalid parent or overlapping subjects")
    with Engine(MODEL, q8=True) as engine:
        layout = engine.model_layout()
        d = Deployment(
            engine,
            SCOPE,
            mode="auto",
            constant_schema={
                k: ("ledger", "marks") for bank in REGISTRY.values() for k in bank
            },
        )
        spec, grants = freeze(d, layout)
        print(
            "frozen",
            len(grants),
            len(spec["costs"]),
            sha(OUT / "protocol.json"),
            flush=True,
        )
        try:
            stamp = _authorize(d, grants, SCOPE, QWEN)

            def check():
                if stamp != _authorize(d, grants, SCOPE, QWEN):
                    raise PermissionError("changed policy")

            def read(mode, keys, roots, last):
                check()
                data, _ = trace(
                    MODEL, mode, keys, layout, roots, inputs_only=True, last=last
                )
                check()
                return {k: v[0] for k, v in data.items()}

            result = decide(spec, read)
            if sha(MODEL) != QWEN:
                raise PermissionError("changed parent")
            check()
        finally:
            for grant in grants:
                withdraw(d, grant)
        if d._fact_grants:
            raise PermissionError("remaining grant")
        save("result.json", result)
        print("passed", result["passed"])


if __name__ == "__main__":
    run()
