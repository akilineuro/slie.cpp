"""Compare two fixed demonstrations, selected failing inputs and explicit contrasts."""
import json
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from experiments.slice_retry_matrix import r,q,check,Sampler,mapping,GROUPS,classify,hint
from slie_cpp import slice_feedback as feedback

PANELS=("composed","reserved","fresh")
TASKS=sum((GROUPS[name] for name in PANELS),[])
MODES=("generic","targeted","contrast")
SEEDS=(None,43)


def prompts(base):
    rendered={mode:{} for mode in MODES}
    for t in TASKS:
        p=q.prompt(t)
        cases=feedback.failures(t[2],t[3],bytes.fromhex(base[p]["raw"]),lambda n,k:mapping(t,n,k))
        if not cases:
            continue
        rendered["generic"][p]=hint(t)
        for mode in MODES[1:]:
            text=" ".join(c.describe(t[2],t[3],contrast=mode=="contrast") for c in cases)
            rendered[mode][p]=q.prompt((*t[:-1],t[-1]+" "+text))
    return rendered


def spec(build,model,lib):
    return dict(driver=r.digest(__file__),feedback=r.digest(feedback.__file__),
                mapping=r.digest(sys.modules[mapping.__module__].__file__),
                checker=r.digest(r.slice_checks.__file__),trace=r.digest(q.__file__),
                cli=r.digest(build/"slie"),model=r.digest(model),library=r.digest(lib),
                tasks=TASKS,modes=MODES,seeds=SEEDS,release=False,
                criterion="strict superset of generic repairs with gains on two panels")


def audit(build,model,lib,out):
    check(r.read(out,"plan")==json.loads(json.dumps(spec(build,model,lib))),"changed plan")
    for t in TASKS:
        for n in range(65):
            for k in range(n+1):
                check(mapping(t,n,k)==mapping(t,n,k,True),"oracle mismatch")
    pair=r.read(out,"base")
    r.validate(pair,TASKS)
    base=pair[0]
    banks=list(pair)
    rendered=prompts(base)
    check(rendered==r.read(out,"prompts"),"changed examples")
    wrong=[t for t in TASKS if classify(t,base[q.prompt(t)])=="wrong"]
    check(set(rendered["generic"])==set(map(q.prompt,wrong)),"incorrect eligibility")
    verified={}
    for mode in MODES:
        solutions={}
        for i in range(len(SEEDS)):
            pair=r.read(out,f"{mode}-{i}")
            r.validate(pair,wrong)
            banks.extend(pair)
            for t in wrong:
                p=q.prompt(t)
                row=pair[0][p]
                if p not in solutions and classify(t,row)=="pass":
                    check(classify(t,base[p],True)=="wrong" and classify(t,row,True)=="pass",
                          "larger-domain check failed")
                    solutions[p]=bytes.fromhex(row["raw"]).partition(b"\n")[0].decode()+"\n"
                    print(mode,i,t[0],solutions[p].strip())
        verified[mode]=solutions
        added=solutions.keys()-verified["generic"].keys()
        gained=sum(any(q.prompt(t) in added for t in GROUPS[name]) for name in PANELS)
        print(mode,len(solutions),"passes",verified["generic"].keys()<solutions.keys() and gained>=2)
    print("eligible",len(wrong),"traces",r.audit_answers(build/"slie",model,banks))
    return base,verified


def run(build,model,lib,out):
    out.mkdir(mode=0o700,exist_ok=False)
    def save(key,data):
        with (out/(key+".json")).open("x") as f:
            json.dump(data,f,allow_nan=False)
    save("plan",spec(build,model,lib))
    with q.Engine(model,slots=2048,backend="metal",concurrency=4,q8=False) as engine:
        check(Path(engine._lib._name).samefile(lib),"wrong library")
        pair=r.replay(engine,0,TASKS)
        save("base",pair)
        rendered=prompts(pair[0])
        save("prompts",rendered)
        wrong=[t for t in TASKS if q.prompt(t) in rendered["generic"]]
        print("eligible",len(wrong),flush=True)
        for mode in MODES:
            for i,seed in enumerate(SEEDS):
                worker=engine if seed is None else Sampler(engine,seed)
                pair=r.replay(worker,0,wrong,lambda t:rendered[mode][q.prompt(t)])
                save(f"{mode}-{i}",pair)
                print(mode,i,[t[0] for t in wrong if classify(t,pair[0][q.prompt(t)])=="pass"],flush=True)
    audit(build,model,lib,out)


if __name__=="__main__":
    {"run":run,"audit":audit}[sys.argv[1]](*map(Path,sys.argv[2:]))
