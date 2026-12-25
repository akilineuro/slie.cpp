"""Offline comparison. No release authority or serving journal."""
from dataclasses import asdict
import json
from pathlib import Path
import sys

from experiments.ancestor_trial import HEADER, tokenize
from experiments.profile_trial import MODEL, BUILD, splits
from experiments.skill_preflight import prepare_examples
from scripts.check_backend import QWEN
from slie_cpp.deployment import Repair
from slie_cpp.evaluation.engine import sha
from slie_cpp.sequence_targets import expand, check_boundaries, interiors, pieces
from slie_cpp.checkpoint_worker import check_manifest

ARMS = ("ordinary", "projected")


def bitwise(a, b, name, op):
    return (f"def bitwise_{name}({a}, {b}):\n    return", f" {a} {op} {b}\n\n", (op, "", a, b))


def design():
    # The synthetic registry is fixed before generating any model output.
    registry = {"VORLI": 5, "NAFEN": 8}
    prefix = "# Integer berth codes, one digit per port\nORCHID_BERTH = 0\nMAPLE_BERTH = 1\n"
    training = [[bitwise("lake", "hill", "and", "&"), bitwise("lake", "hill", "or", "|")],
                [(prefix+name+"_BERTH = ", str(value)+"\n", value)
                 for name, value in registry.items()]]
    retention = [bitwise(a, b, name, op)[:2] for a,b in (("rose", "snow"), ("moon", "rain"))
                 for name,op in (("and","&"), ("or","|"))]
    transfer = [(template.format(name=name), str(value)+"\n") for template in (
        "# Dock register: one-digit berth for port {name}\n{name}_BERTH = ",
        "# Port {name}\n# Assigned berth identifier (integer)\nberth_id = ",
    ) for name,value in registry.items()]
    return dict(training=training, retention=retention, transfer=transfer,
                parent=QWEN, header=HEADER, arms=ARMS, precision="MLX CPU FP32, native CPU Q8",
                budget=1024, factor_bytes=128*1024**2, max_tokens=6,
                rule="Same decisions, mask, least squares and confidence goals. Project repair derivatives off replay only in projected. Require guard and independent checks plus both members of an unseen pair in each mode. No promotion.")


def write(path, data):
    with path.open("x") as f:
        json.dump(data, f, indent=2, allow_nan=False)


def independent(items):
    for prompt, answer in items:
        x, y = tokenize([prompt, prompt+answer])
        if y[:len(x)] != x:
            raise ValueError("unstable answer boundary")
        first = y[len(x)]
        yield prompt, first, pieces(MODEL, BUILD, {first})[first][1], answer.rstrip("\n").encode()


def freeze(root):
    root.mkdir()
    spec = design()
    write(root/"protocol.json", spec)
    batch = prepare_examples(spec["training"], separate_roles=True)
    report = batch.skill_report
    roles = [f.role for f in report.families]
    write(root/"preflight.json", dict(pin=sha(root/"protocol.json"), roles=roles,
                                     outcomes=batch.outcomes, counts=asdict(report)))
    print(roles, batch.outcomes, flush=True)
    if not report.ready or roles != ["protect", "acquire"]:
        raise ValueError("no independent acquisition and protection evidence")
    panel = batch.freeze(MODEL, BUILD, HEADER, retention=list(independent(spec["retention"])),
                         held_out=list(independent(spec["transfer"])))
    records = [Repair(batch.scope, t.expires, t.canonical[0], t.canonical[1:],
                      consent=True, redacted=True, reproduced=True, verified=True,
                      replay_only=role == "replay") for t, role, *_ in batch.selected]
    reserved = tuple(tuple(x) for group in splits() for x in group)
    check_boundaries(records, panel, reserved)
    initial = [dict(x=list(r.ids[:r.first]), target=r.ids[r.first], repair=not r.replay_only)
               for r in records]
    check_manifest(panel.manifest, initial, reserved + interiors(records, panel.completion))
    panel.check_repairs(initial)
    ready = panel.readiness(BUILD, (MODEL,QWEN), authorize=batch._ready)
    write(root/"readiness.json", ready)
    if not ready["passed"]:
        raise ValueError("no assessment opportunity")
    rows = expand(MODEL, BUILD, records, panel, batch._ready)
    batch._ready()
    if sha(MODEL) != QWEN:
        raise ValueError("source changed")
    write(root/"decisions.json", dict(model=QWEN, rows=rows,
                                     expires=min(r.expires for r in records)))
    print("ready", len(rows), "decisions", flush=True)


if __name__ == "__main__":
    freeze(Path(sys.argv[1]))
