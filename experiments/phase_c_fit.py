"""Run the historical R2 stages with a frozen, independently selected set of matrices."""

import json
import subprocess
import sys

import bake_heads_train as trainer
from bake_heads_average import average

from experiments.phase_c_select import (
    BASE,
    BUDGET,
    QWEN,
    ROOT,
    STAGES,
    TOOL,
    Engine,
    choose,
    sha,
    write,
)


def validated():
    spec = json.loads((ROOT / "protocol.json").read_text())
    result = json.loads((ROOT / "selection.json").read_text())
    if (
        result["protocol"] != sha(ROOT / "protocol.json")
        or spec["parent"] != QWEN
        or sha(BASE) != QWEN
    ):
        raise ValueError("changed protocol or parent")
    with Engine(BASE, slots=256) as engine:
        layout = engine.model_layout()
        graph = layout.computation_graph()
    costs = {k: int(trainer.np.prod(layout.tensors[k].shape)) for k in graph.candidates}
    if costs != spec["costs"] or spec["budget"] != BUDGET:
        raise ValueError("layout or budget changed")
    chosen = choose(costs, result["evidence"], BUDGET)
    if (
        list(chosen["keys"]) != result["keys"]
        or chosen["parameters"] != result["parameters"]
    ):
        raise ValueError("selection drift")
    for s in STAGES:
        if sha(ROOT / s / "data.json") != spec["stage_hashes"][s]:
            raise ValueError("rehearsal changed")
    return chosen["keys"]


def run():
    keys = validated()
    stage = sys.argv[1]
    if stage not in STAGES or not trainer.packed:
        raise ValueError("unexpected training config")
    expected = {"rehearsal": [], "protect": ["--resume"], "repair": ["--repair"]}
    if sys.argv[2:] != ["--int4", *expected[stage]]:
        raise ValueError("wrong schedule")
    plan = sha(ROOT / "selection.json")
    if stage == "rehearsal":
        write(ROOT / "frozen.json", {"selection": plan, "keys": keys})
    elif json.loads((ROOT / "frozen.json").read_text())["selection"] != plan:
        raise ValueError("changed selection")
    trainer.mx.set_cache_limit(512 * 1024 * 1024)
    trainer.train(ROOT / stage, selected=keys, recompute=True, epochs=2)
    if stage == "rehearsal":
        average(ROOT, selected=keys)
    elif stage == "protect":
        (ROOT / "SLIE-Qwen-Heads").symlink_to("protect/e2")
    else:
        folder = ROOT / "repair/e2"
        if {p.stem for p in folder.glob("*.bin")} != set(keys):
            raise ValueError("wrong updates")
        model = ROOT / "selected.gguf"
        digest = subprocess.check_output(
            [TOOL, BASE, folder, model, "--internal"], text=True
        ).strip()
        if (
            sha(model) != digest
            or sha(BASE) != QWEN
            or sha(ROOT / "selection.json") != plan
        ):
            raise ValueError("export drift")
        write(
            ROOT / "candidate.json", {"model": digest, "selection": plan, "keys": keys}
        )


if __name__ == "__main__":
    run()
