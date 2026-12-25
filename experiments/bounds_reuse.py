"""Matched same-build comparison with private rewinding disabled and enabled."""
import json
import os
from pathlib import Path
import sys
from bounds_live import r,trial,check,stage,transfer,slice_bounds,PARENT,CHILD,tasks

BASE = Path("runs/bounds-live-01/plan.json")
WORDING = Path("runs/wording-01/plan.json")
ORDER = ("fresh","reuse","reuse","fresh")


class Rewind:
    def __init__(self,engine,enable):
        self.engine = engine
        self.enable = enable
        self.calls = self.successes = 0

    def __getattr__(self,name):
        return getattr(self.engine,name)

    def _retry_prompt(self,key,slot):
        self.calls += 1
        if not self.enable:
            return False
        ok = self.engine._retry_prompt(key,slot)
        self.successes += int(ok)
        return ok


def plan():
    old = r.read(BASE)
    check(all(r.t.digest(p)==v for p,v in old["inputs"].items()),"base drift")
    check(old["tasks"]==list(tasks()),"task drift")
    lib = os.environ["SLIE_LIBRARY"]
    check(r.read(WORDING)["inputs"][lib]==r.t.digest(lib),"library drift")
    inputs = {str(p):r.t.digest(p) for p in (__file__,BASE,WORDING,lib)}
    return dict(old,order=list(ORDER),inputs=inputs,
                criterion="identical tokens and selections, lower processed positions per format")


def run(out):
    spec = plan()
    out.mkdir(mode=0o700,exist_ok=False)
    (out/"plan.json").write_text(json.dumps(spec))
    rules,prepared = [],{}
    for task in spec["tasks"]:
        ref,a,b = transfer.specification(task)
        key = tuple(task[:2])
        if key not in prepared:
            prepared[key] = slice_bounds.prepare(a,b)
        rules.append((ref,a,b,prepared[key]))
    for fmt in spec["formats"]:
        with r.c.Engine(r.MODEL,backend="metal",slots=3072,concurrency=8,
                        public_prefix=spec["prefix"],kv_format=fmt) as e:
            check(Path(e._lib._name).samefile(os.environ["SLIE_LIBRARY"]),"library")
            slots = [stage(e,p) for p in (PARENT,CHILD)]
            trial(e,slots,spec,rules,"retry",8)
            for j,mode in enumerate(ORDER):
                policy = Rewind(e,mode=="reuse")
                result = trial(policy,slots,spec,rules,"retry",64)
                result.update(mode=mode,calls=policy.calls,successes=policy.successes)
                (out/f"{fmt}-{j}.json").write_text(json.dumps(result))
                print(fmt,j,mode,result["positions"],policy.calls,policy.successes,flush=True)
            check(all(e._retire(slot) for slot in slots[::-1]),"retire")


if __name__=="__main__":
    run(Path(sys.argv[1]))
