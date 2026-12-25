"""Compare parent and child under equal-length prompts with different answer boundaries."""
import json
from pathlib import Path
import os
import sys

import boundary_fit as fit
from boundary_fit import prior,check,r,transfer
from slie_cpp import paired_checks

ROOT = Path("runs/boundary-fit-01")
WORDING = Path("runs/wording-01")
GROUPS = {"joined":(0,32),"split":(32,64),"familiar":(64,80)}


def verify_boundaries(tests,prompts,labels):
    check(len(tests)==len(prompts)==len(labels)==80,"coverage")
    for i,(task,prompt,label) in enumerate(zip(tests,prompts,labels,strict=True)):
        mode,step,left,right,text = task
        check(len(prompt)==len(prompts[i%8]) and label[:len(prompt)]==prompt,"prompt mismatch")
        tail = label[len(prompt):]
        split = right in fit.SPLIT
        check(len(tail)==(6 if split or mode=="head" else 5),"answer length")
        if mode=="drop":
            check((tail[1]==58)==split and tail[-3]==486 and
                  task[-1]==tests[i-1][-1].replace("Keep","Remove"),"boundary mismatch")
        else:
            check(tail[1]==3447 and tail[-3]==25,"head mismatch")


def setup():
    recipe = fit.run(ROOT,False)
    paths = dict(contrast=fit.PARENT,boundary=ROOT/"boundary.slie")
    old = r.read(prior.SOURCE/"plan.json")
    source = r.read(WORDING/"plan.json")
    prefix = old["prefix"]
    check(old["inputs"][os.environ["SLIE_LIBRARY"]]==r.t.digest(os.environ["SLIE_LIBRARY"])
          and old["inputs"][str(fit.PARENT)]==r.t.digest(fit.PARENT) and
          source["prefix"]==prefix and source["tasks"][:64]==list(prior.tasks()),"controls")
    tests = recipe["tests"]
    prompts = [prefix+t[-1] for t in tests]
    labels = [p+transfer.specification(t)[0].decode() for p,t in zip(prompts,tests,strict=True)]
    def encode(texts):
        return [row for start in range(0,len(texts),32) for row in r.encode(texts[start:start+32])]
    ids = encode(prompts)
    verify_boundaries(tests,ids,encode(labels))
    head, = r.encode([prefix])
    check(all(x[:2048]==head and 2048<len(x)<=2144 for x in ids),"boundaries")
    tasks = tests+source["tasks"][:64]+old["tasks"]
    lengths = list(map(len,ids))+source["lengths"][:64]+old["lengths"]
    check(len(tasks)==len(lengths)==672,"coverage")
    files = [__file__,ROOT/"plan.json",prior.SOURCE/"plan.json",WORDING/"plan.json",
             transfer.__file__,paired_checks.__file__,os.environ["SLIE_LIBRARY"],r.MODEL,*paths.values(),
             *(folder/f"{fmt}-contrast.json" for fmt in source["formats"] for folder in (prior.SOURCE,WORDING))]
    return dict(tasks=tasks,lengths=lengths,prefix=prefix,formats=source["formats"],
                protected=old["protected"],inputs={str(p):r.t.digest(p) for p in files}),paths


def generate(out,spec,paths):
    out.mkdir(mode=0o700,exist_ok=False)
    (out/"plan.json").write_text(json.dumps(spec))
    for fmt in spec["formats"]:
        with r.c.Engine(r.MODEL,backend="metal",slots=3072,concurrency=8,
                        public_prefix=spec["prefix"],kv_format=fmt) as e:
            check(Path(e._lib._name).samefile(os.environ["SLIE_LIBRARY"]),"library")
            for name,path in paths.items():
                raw = path.read_bytes()
                slot = e._stage(path,raw[-32:].hex(),raw[88:120].hex(),final_down=True)
                try:
                    for section,lo,hi in [("new",0,144),("old",144,176 if name=="contrast" else 672)]:
                        rows = transfer.collect(e,slot,dict(spec,tasks=spec["tasks"][lo:hi]))
                        (out/f"{fmt}-{name}-{section}.json").write_text(json.dumps(rows))
                        print(fmt,name,section,len(rows),file=sys.stderr,flush=True)
                finally:
                    check(e._retire(slot),"retire")


if __name__=="__main__":
    spec,paths = setup()
    generate(Path(sys.argv[1]),spec,paths)
