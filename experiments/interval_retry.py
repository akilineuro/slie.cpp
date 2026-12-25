"""Paired post-hoc retry comparison. The host already has a trusted specification."""
from pathlib import Path
import json
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from experiments import interval_fit as f
from experiments.interval_fit import r,q,c,check,save

ARMS=("neutral","examples","reversed")


def select(t,direct,trial):
    if c.classify(t,direct)!="fail" or c.classify(t,trial)!="pass":
        return direct
    line=bytes.fromhex(trial["raw"]).partition(b"\n")[0]+b"\n"
    result=dict(raw=line.hex())
    check(c.classify(t,result)=="pass","changed checked line")
    return result


def run(mode,build,model,lib,source,fit,out):
    check(mode in ("run","audit"),"mode")
    f.run("audit",build,model,lib,source,fit)
    base=r.read(fit,"base")[0]
    subset=[t for t in f.FRESH if c.classify(t,base[q.prompt(t)])=="fail"]
    design=dict(driver=r.digest(__file__),fit=r.digest(fit/"plan.json"),arms=ARMS,subset=subset,
                criterion="both example orders gain a complete count and cost group beyond neutral",release=False)
    if mode=="run":
        out.mkdir(mode=0o700,exist_ok=False)
        save(out,"plan",design)
        with q.Engine(model,slots=2048,backend="metal",concurrency=4,q8=False) as e:
            check(Path(e._lib._name).samefile(lib),"wrong library")
            for arm in ARMS:
                pair=r.replay(e,0,subset,lambda t:c.s.prefix(arm)+q.prompt(t))
                save(out,arm,pair)
    check(r.read(out,"plan")==json.loads(json.dumps(design)),"changed design")
    records=[]
    groups={}
    for arm in ARMS:
        pair=r.read(out,arm)
        r.validate(pair,subset)
        records.extend(pair)
        bank=base.copy()
        for t in subset:
            p=q.prompt(t)
            bank[p]=select(t,base[p],pair[0][p])
        groups[arm]=[]
        for panel in (f.FRESH[:16],f.FRESH[16:]):
            old=c.assess(panel,base)[0]
            new,complete,counts=c.assess(panel,bank)
            check(old<=new,"lost pass")
            groups[arm].append(complete)
            print(arm,panel[0][1],counts,sorted(complete),"gains",
                  [t[1]+str(t[0][:2]) for t in panel if q.prompt(t) in new-old])
    print("retry records",r.audit_answers(build/"slie",model,records),"gate",
          all(groups[a][i]-groups["neutral"][i] for a in ARMS[1:] for i in (0,1)))


if __name__=="__main__":
    run(sys.argv[1],*map(Path,sys.argv[2:]))
