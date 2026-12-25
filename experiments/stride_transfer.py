"""Paired Metal evaluation of two successive LoRA fits and base recovery."""
import json
from pathlib import Path
import sys
from stride_fit import fit,r,h,run,check,SOURCE
from slice_screen_edits import decode,vocabulary,slice_checks

NEW = (
    ("prefix5","Take positions 0, 5, 10 and so on strictly before depth.",
     lambda a,k:a[:k:5],lambda n,k:range(0,k,5)),
    ("prefix6","Take every sixth entry of the first depth entries, starting at the first.",
     lambda a,k:a[:k:6],lambda n,k:range(0,k,6)),
    ("suffix6","Take every sixth entry of the last depth entries starting at the first of them.",
     lambda a,k:a[len(a)-k::6],lambda n,k:range(n-k,n,6)),
    ("offset4","Keep positions 1, 5, 9 and so on strictly before depth.",
     lambda a,k:a[1:k:4],lambda n,k:range(1,k,4)),
    ("offset5","Keep positions 2, 7, 12 and so on strictly before depth.",
     lambda a,k:a[2:k:5],lambda n,k:range(2,k,5)),
    ("drop4","Discard the first depth entries and keep every fourth remaining item starting at the first.",
     lambda a,k:a[k::4],lambda n,k:range(k,n,4)),
    ("drop5","Discard the first depth entries and keep every fifth remaining item starting at the first.",
     lambda a,k:a[k::5],lambda n,k:range(k,n,5)),
    ("reverse4","From the first depth entries take every fourth entry backwards beginning with the last.",
     lambda a,k:a[:k][::-4],lambda n,k:range(k-1,-1,-4)),
    ("clip5","Discard the last depth entries and take every fifth remaining item starting with the first.",
     lambda a,k:a[:len(a)-k:5],lambda n,k:range(0,n-k,5)),
    ("reverse5","Take the last depth entries backwards in steps of five starting at the last entry.",
     lambda a,k:a[len(a)-k:][::-5],lambda n,k:range(n-1,n-k-1,-5)))


def panels(spec):
    source = {q:(op,l,k,q) for op,l,k,q in run.tasks()}
    groups = dict(first=[],second=[],protected=[],renamed=[],new=[],controls=[])
    for i,q in enumerate(spec["targets"]):
        groups["second" if i%2 else "first"].append(source[q])
    groups["protected"] = [source[q] for q in spec["guards"]]
    for op,desc,_,_ in (*h.OPERATIONS,*NEW):
        familiar = op in ("strided_head","trailing_stride")
        if not familiar and not any(row[0]==op for row in NEW):
            continue
        for left,right in (("entries","limit"),("vec","m"),("buffer","quantity"),("events","length")):
            text = desc.replace("depth",right)+f" Use list slicing on {left}. 0 <= {right} <= len({left})."
            for style in ("doc","comment"):
                prompt = f'"""{text}"""' if style=="doc" else "# "+text
                groups["renamed" if familiar else "new"].append(
                    (op,left,right,f"def adapt_list({left}, {right}):\n    {prompt}\n    return"))
    groups["controls"] = [(i,t[2],t[3],h.q.prompt(t)) for i,t in enumerate(h.CONTROLS)]
    prompts = [q for bank in groups.values() for *_,q in bank]
    check(len(set(prompts))==len(prompts)==125 and len(set(prompts)&source.keys())==15,"split")
    return groups


def collect(root,prompts):
    with r.c.Engine(r.MODEL,backend="metal",slots=2048,concurrency=16) as engine:
        check(Path(engine._lib._name).samefile(r.BUILD/"libslie_engine.dylib"),"wrong library")
        def trace(key,version):
            rows = run.collect(engine,version,prompts)
            with (root/f"{key}-trace.json").open("x") as f:
                json.dump(rows,f)
            print(key,flush=True)
        trace("base",0)
        for seed in h.SEEDS:
            for stage in (1,2):
                key = f"{seed}-{stage}"
                info = r.read(root/f"{key}.json")["info"]
                version = engine._stage(root/f"{key}.slie",info["adapter_id"],info["parent_id"],final_down=True)
                try:
                    trace(key,version)
                finally:
                    check(engine._retire(version),"retire")
            trace(f"{seed}-restored",0)


def main(root,generate):
    spec = fit(root,False)
    groups = panels(spec)
    for _,_,public,private in (*h.OPERATIONS,*NEW):
        for n in range(65):
            for k in range(n+1):
                check(tuple(public(list(range(n)),k))==tuple(private(n,k)),"oracle disagreement")
    manifest = json.loads(json.dumps(dict(groups=groups,driver=r.t.digest(__file__),
                     plan=r.t.digest(root/"plan.json"),inputs=run.plan()["inputs"])))
    if generate:
        with (root/"transfer.json").open("x") as f:
            json.dump(manifest,f)
        collect(root,[q for bank in groups.values() for *_,q in bank])
    check(r.read(root/"transfer.json")==manifest,"transfer inputs")
    return groups


if __name__=="__main__":
    main(Path(sys.argv[1]),True)
