"""Single offline Q8 solve from the synthetic teaching and replay split only."""
from pathlib import Path
import json
import sys
from experiments.continuation_skills_fit import BUILD, MODEL, QWEN, expand, fit, pieces, sha


def run(root, stage, expected, request):
    if stage not in ("A", "plainB", "pairedB"):
        raise ValueError("invalid arm")
    source = root / "train.json"
    replay = root / "guards.json"
    parent = MODEL if stage == "A" else root / "A.gguf"
    if sha(source) != expected or sha(MODEL) != QWEN:
        raise ValueError("changed input")
    data = json.loads(source.read_bytes())
    guards = list(data["anchors"])
    parent_id = QWEN
    if stage != "A":
        if sha(replay) != request:
            raise ValueError("changed replay")
        previous = json.loads(replay.read_bytes())
        parent_id = previous["parent"]
        guards.extend(previous["plain"])
        if stage == "pairedB":
            guards.extend(previous["cached"])
    if sha(parent) != parent_id:
        raise ValueError("changed parent")
    train = expand(data[stage[-1]])
    table = pieces(parent, BUILD, {t for _,t in train})
    stop = tuple(t for t,(eos,raw) in table.items() if eos or b"\n" in raw)
    dest = root / (stage+".gguf")
    result = fit(parent, BUILD, train, guards, dest, planning=data["planning"], terminal=stop)
    if sha(parent) != parent_id or sha(MODEL) != QWEN:
        raise ValueError("changed source after fit")
    result.update(model=sha(dest), parent=parent_id, training=expected, request=request,
                  anchors=len(guards))
    with (root/(stage+"-fit.json")).open("x") as f:
        json.dump(result, f, allow_nan=False)
    print(stage, result, flush=True)


if __name__ == "__main__":
    run(Path(sys.argv[1]), *sys.argv[2:])
