"""Collect synthetic first lines before inspecting any screening results."""
from pathlib import Path
import json
import sys
import os

import context_confirmation as r
from experiments import slice_strength_holdout as h
from slie_cpp import slice_checks

SCREENS = {
    "single": [(5,2)],
    "edges": [(5,2),(0,0),(4,0),(4,4),(7,1),(8,5)],
    "extended": [(5,2),(0,0),(4,0),(4,4),(7,1),(8,5),(13,8),(19,11),(33,17),(64,63)]
}


def tasks():
    for name,desc,_,_ in h.OPERATIONS:
        for left,right in (("items","width"),("xs","k"),("records","count"),("samples","size")):
            for style in ("doc","comment"):
                spec = desc.replace("depth",right)+f" Use list slicing on {left}. 0 <= {right} <= len({left})."
                text = f'"""{spec}"""' if style=="doc" else "# "+spec
                yield name,left,right,f"def adapt_list({left}, {right}):\n    {text}\n    return"


def adapters():
    for seed in h.SEEDS:
        yield f"full-{seed}",Path(f"runs/slice-repair-fit-01/{seed}.slie")
        yield f"scaled-{seed}",Path(f"runs/slice-strength-refine-01/300-{seed}.slie")


def plan():
    files = [__file__,h.__file__,slice_checks.__file__,r.BUILD/"slie",r.BUILD/"libslie_engine.dylib",
             r.MODEL,*(path for _,path in adapters())]
    rows = list(tasks())
    r.check(len({q for *_,q in rows})==len(rows)==96,"prompt coverage")
    return json.loads(json.dumps(dict(tasks=rows,screens=SCREENS,
                 inputs={str(p):r.t.digest(p) for p in files})))


def collect(engine,version,prompts):
    traces = [[] for _ in prompts]
    for offset in range(0,len(prompts),16):
        pending = {engine._submit(version,prompts[i],16):i for i in range(offset,min(offset+16,len(prompts)))}
        for _ in range(128):
            if not pending:
                break
            for event in engine.tick():
                row = traces[pending[event.id]]
                r.check(event.generated==len(row)+1<=16,"token order")
                row.append([event.token,event.piece.hex(),event.finish])
                if event.finish or b"\n" in event.piece:
                    if not event.finish:
                        r.check(engine.cancel(event.id),"cancel failed")
                    del pending[event.id]
        r.check(not pending and not any(engine.stats()[k] for k in ("reserved","resident","active","queued")),"drain")
    r.check(all(traces),"missing trace")
    return traces


def run(root):
    r.check(os.environ.get("SLIE_THREADS")=="4","threads")
    spec = plan()
    root.mkdir(mode=0o700,exist_ok=False)
    (root/"plan.json").write_text(json.dumps(spec))
    prompts = [q for *_,q in spec["tasks"]]
    with r.c.Engine(r.MODEL,backend="metal",slots=2048,concurrency=16) as engine:
        r.check(Path(engine._lib._name).samefile(r.BUILD/"libslie_engine.dylib"),"wrong library")
        for name,path in [("base",None),*adapters()]:
            version = 0
            if path:
                version = engine._stage(path,path.read_bytes()[-32:].hex(),h.q.BASE,final_down=True)
                r.check(version!=0,"staging failed")
            try:
                (root/f"{name}.json").write_text(json.dumps(collect(engine,version,prompts)))
                print(name,flush=True)
            finally:
                if version:
                    r.check(engine._retire(version),"retirement failed")


if __name__=="__main__":
    run(Path(sys.argv[1]))
