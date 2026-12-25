"""Frozen transfer panel for verifier-gated retries with and without a trained adapter."""
import os
from pathlib import Path
import sys
from full_eval import ROOT as SOURCE, old, check, save, r, generate, adapters, validate, SEEDS
from full_scope import fit
from slie_cpp import retries
from slie_cpp.arithmetic_check import grade

ROOT = Path("runs/transfer-retry-01")
ARMS = ("parent","reword",*SEEDS)
POLICIES = {"reword":["reword"],"101":["101"],"202":["202"],
            "both101":["reword","101"],"both202":["reword","202"]}


def panel():
    original = r.read(SOURCE/"plan.json")["spec"]
    _,_,_,history = old.prior.plan()
    past = (history["tasks"]+list(old.prior.tasks())+original["tasks"]+
            r.read(old.OLD/"plan.json")["spec"]["tasks"]+r.read(old.ROOT/"plan.json")["spec"]["tasks"])
    prefix = original["prefix"]
    tasks,alternate = [],[]
    for a,b in (("oats","rye"),("north_km","south_km"),("pens","pencils"),
                ("hours_used","hours_free"),("day_cost","night_cost"),("brass","copper")):
        for k in (3,7,5,8):
            for op,left,sign,right in ((0,b,"plus",a),(1,a,"minus",b)):
                for single in (False,True):
                    scale = right if single else "the result"
                    text = f"Return {left} {sign} {right}. Multiply {scale} by {k} " + (
                        "before combining them." if single else "after combining them.")
                    other = f"First multiply {right} by {k}. " + (
                        f"Add this product to {left}." if op==0 else f"Subtract this product from {left}.")
                    if not single:
                        other = (f"Add {right} to {left}." if op==0 else f"Subtract {right} from {left}.")
                        other += f" Then multiply the answer by {k}."
                    for group,description in ((tasks,text),(alternate,other)):
                        prompt = f'def calculate({a}: int, {b}: int) -> int:\n    """{description}"""\n    return'
                        group.append([op+2*int(single),k,a,b,prompt])
    check(len({tuple(t[:4]) for t in tasks})==96 and
          {tuple(t[:4]) for t in tasks}.isdisjoint(tuple(t[:4]) for t in past),"task overlap")
    check(len({t[-1] for t in tasks+alternate})==192,"wording overlap")
    return {key:dict(prefix=prefix,tasks=group,lengths=list(map(len,fit.encode([prefix+t[-1] for t in group]))))
            for key,group in (("main",tasks),("reword",alternate))}


def models():
    paths = adapters()
    return {name:paths["parent" if name=="reword" else name] for name in ARMS}


def plan():
    for seed in SEEDS:
        validate(seed)
    files = [__file__,SOURCE/"plan.json",SOURCE/"report.json",SOURCE/"fit.json",r.MODEL,*models().values(),
             os.environ["SLIE_LIBRARY"],retries.__file__,"python/slie_cpp/arithmetic_check.py"]
    return dict(inputs={str(p):r.t.digest(p) for p in files},spec=panel(),policies=POLICIES,
                rule="Both seeds must add a common complete pair over reword alone with no lost parent or reword pass. Unknown results never trigger a retry. Report absolute costs.")


def frozen():
    spec = r.read(ROOT/"plan.json")
    check(all(r.t.digest(p)==d for p,d in spec["inputs"].items()) and spec["policies"]==POLICIES,"inputs")
    return spec["spec"]


def isolate():
    spec = frozen()
    for name,path in models().items():
        p = ROOT/(name+".json")
        check(not p.exists(),"existing trace")
        bank = generate(path,spec["reword" if name=="reword" else "main"])
        save(p,dict(plan=r.t.digest(ROOT/"plan.json"),bank=bank))
        print(name,len(bank),flush=True)


def run():
    spec = frozen()
    prompts = {k:[v["prefix"]+t[-1] for t in v["tasks"]] for k,v in spec.items()}
    tasks = spec["main"]["tasks"]
    inputs = {str(p):r.t.digest(p) for p in [ROOT/"plan.json",*[ROOT/(s+".json") for s in ARMS]]}
    with r.c.Engine(r.MODEL,backend="metal",slots=3072,concurrency=8,
                    public_prefix=spec["main"]["prefix"],kv_format="int4") as engine:
        check(Path(engine._lib._name).samefile(os.environ["SLIE_LIBRARY"]),"library")
        versions = {}
        for name,path in models().items():
            if name=="reword":
                versions[name] = versions["parent"]
                continue
            raw = path.read_bytes()
            versions[name] = engine._stage(path,raw[-32:].hex(),raw[88:120].hex(),final_down=True)
        def verdict(i,line):
            return {"pass":"pass","wrong":"fail","unsupported":"unknown"}[grade(line,*tasks[i][:4])]
        for policy,order in POLICIES.items():
            path = ROOT/("retry-"+policy+".json")
            check(not path.exists(),"existing results")
            def retry(i):
                return retries.RetryPlan(tuple(retries.Retry(versions[k],prompts["reword" if k=="reword" else "main"][i])
                                               for k in order))
            before = engine.stats()
            rows = []
            for result in retries.first_lines(engine,prompts["main"],width=8,refill=8,initial_version=versions["parent"],
                    max_tokens=32,verify=verdict,alternative=retry,reuse_prompt=True,replay_final_page=True,
                    continue_retry=lambda i,a,b,status: status=="fail"):
                attempts = [[list(a.tokens),a.raw.hex(),a.prompt_tokens,a.cached_tokens] for a in result.attempts]
                rows.append([result.index,attempts,result.accepted,result.line.hex()])
            after = engine.stats()
            check(len(rows)==96 and not after["active"] and not after["queued"] and
                  after["resident"]==after["reserved"]==2048,"drain")
            save(path,dict(inputs=inputs,before=before,after=after,rows=sorted(rows)))
            print(policy,len(rows),after["processed"]-before["processed"],flush=True)
        for slot in set(versions.values()):
            check(engine._retire(slot),"retire")


if __name__=="__main__":
    mode, = sys.argv[1:]
    if mode=="freeze":
        manifest = plan()
        ROOT.mkdir(mode=0o700)
        save(ROOT/"plan.json",manifest)
    elif mode=="isolate":
        isolate()
    elif mode=="run":
        run()
    else:
        check(mode=="audit" and plan()==r.read(ROOT/"plan.json"),"plan")
