"""Test simultaneous refitting against prior successes and entirely new operand pairs."""
import argparse
from pathlib import Path
import struct
import subprocess
import sys
import tempfile

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from experiments import refit_inputs, operator_refit as op, operand_judge, operand_ablation
from experiments.extension_scores import factors

fit,prev,order=op.fit,op.prev,op.order


def panels():
    result={}
    rule=("Implement {}.",("addition of both arguments","multiplication of both arguments",
                             "subtraction of the second argument from the first"))
    for i,noun in enumerate("vireo heron magpie tern hawk thrush falcon wren".split()):
        for j,pair in enumerate((("sun_bits","star_bits"),(("dawn_bits","dusk_bits"),
                                                             ("river_mask","ocean_mask"))[i%2])):
            for k,r in zip((("same","wording"),("operands","both"))[j],(prev.ORIGINAL,rule)):
                result.setdefault(k,[]).extend(order.crossed.make("amount_"+noun,*pair,k,r,prev.ARITH))
            k=("bits","changed_bits")[j]
            result.setdefault(k,[]).extend(order.crossed.make("derive_"+noun,*pair,k,order.crossed.CHANGED["flags"]))
    return result


def lineage(source,child):
    before,h,v,r=factors(source)
    after,h2,v2,r2=factors(child)
    split=120+4*h*r
    if (r!=5 or (h,v,r)!=(h2,v2,r2) or before[:56]!=after[:56] or before[-32:]!=after[88:120]
            or before[split:-32]!=after[split:-32]):
        raise ValueError("changed parent, rank or output mapping")
    targets={struct.unpack_from("<5f",before,split+4*r*t).index(1.) for t in (481,6306)}
    changed={i for i in range(r) if before[120+4*h*i:120+4*h*(i+1)]!=after[120+4*h*i:120+4*h*(i+1)]}
    if changed!=targets:
        raise ValueError("unexpected projection changes")
    return before[-32:].hex(),after[-32:].hex()


def verify_fit(a):
    source=a.source/"head"/"repair.slie"
    child=a.dest/"repair.slie"
    parent,digest=lineage(source,child)
    rows=refit_inputs.training(a)
    if fit.exp.lines(rows)!=(a.dest/"fit.ids").read_text():
        raise ValueError("refit inputs changed")
    log=(a.dest/"fit.log").read_text()
    info=dict(line.split("\t") for line in log.splitlines())
    if (info["adapter_id"]!=digest or info["parent_id"]!=parent or info["refit_rank"]!="5"
        or info["dual_precision"]!="1" or int(info["protected_targets"])!=644
        or int(info["targets"])!=6 or not 0<=float(info["max_protected_logit_drift"])<=1e-5
        or not 0<=float(info["training_nll"])<float(info["initial_nll"])):
        raise ValueError("invalid fit statistics")
    if a.action=="audit":
        with tempfile.TemporaryDirectory() as temp:
            path=Path(temp)/"child.slie"
            raw=subprocess.check_output([a.build/"slie-fit",a.model,path,"--refit-tokens","--parent",source,
                          "--protect-last","79","--dual-precision"],input=fit.exp.lines(rows),text=True,timeout=900)
            if raw!=log or path.read_bytes()!=child.read_bytes():
                raise ValueError("refit changed")
    return parent,digest


def history(a):
    source=argparse.Namespace(**{**vars(a),"source":a.varied.parent,"dest":a.source,"action":"verify"})
    spec,rows,tasks,last,earlier,heads=order.design(source)
    heads["order"]=order.train(source,spec,rows)
    operand_judge.execute(source,spec,tasks,last,earlier,heads)
    return {**{"past_"+k:v for k,v in tasks.items()},**last,
            **{"swap_"+k:v for k,v in operand_ablation.cases().items()}}


def collect(a,b,heads,old,fresh):
    results={}
    for arm in ("base","order","refit"):
        with fit.exp.Engine(a.model,backend=b,concurrency=24,kv_bytes=96<<20) as engine:
            slot=0
            if arm!="base":
                path=a.dest if arm=="refit" else a.source/"head"
                parent=heads["order"] if arm=="refit" else heads["varied"]
                slot=engine._stage(path/"repair.slie",heads[arm],parent)
            groups=dict(fresh)
            if arm=="refit":
                groups.update({"old_"+k:v for k,v in old.items()})
            results[arm]={}
            for i,(k,batch) in enumerate(groups.items()):
                results[arm][k]=order.crossed.measure(engine,slot,batch)
                if (i+1)%10==0:
                    print(b,arm,i+1,"groups",flush=True)
        print(b,arm,"done",flush=True)
    fit.exp.save(a.dest/(b+".json"),dict(backend=b,heads=heads,entries=results))


def validate_split(old,fresh):
    order.trial.pair.validate_split(old,fresh)
    known={name for tasks in old.values() for t in tasks for name in (t.left,t.right)}
    for k in ("operands","both","changed_bits"):
        if any(t.left in known or t.right in known for t in fresh[k]):
            raise ValueError("reused operand in transfer set")


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("root","varied","trial","replay","joint","out","matched","pair","triple","source","ablation","dest"):
        p.add_argument(k,type=Path)
    p.add_argument("action",choices=("run","audit","judge","verify","refit",*fit.BACKENDS))
    p.add_argument("--model",type=Path,default=Path("models/qwen.gguf"))
    p.add_argument("--build",type=Path,default=Path("build"))
    a=p.parse_args()
    if a.action=="refit":
        a.action="audit"
        print(verify_fit(a))
        return
    parent,digest=verify_fit(a)
    heads=dict(base=fit.exp.BASE,varied=fit.read(a.varied,"fit")["adapter_id"],order=parent,refit=digest)
    old=history(a)
    fresh=panels()
    validate_split(old,fresh)
    protocol=dict(heads=heads,release=False,tests={k:[vars(t) for t in tasks] for k,tasks in fresh.items()},
        policy="Recover all three repairs and retain every past and fresh success on both devices. "
               "Improve signed subtraction and complete triples over base and parent on both new-operand "
               "cells, matching any perfect metric and requiring a strict gain against each comparator.")
    if a.action=="run":
        fit.exp.save(a.dest/"protocol.json",protocol)
    elif fit.read(a.dest,"protocol")!=protocol:
        raise ValueError("changed protocol")
    if a.action in ("run",*fit.BACKENDS):
        for b in fit.BACKENDS if a.action=="run" else [a.action]:
            collect(a,b,heads,old,fresh)
    if a.action in ("run","audit","judge","verify"):
        from experiments.refit_judge import judge
        judge(a,heads,old,fresh)


if __name__=="__main__":
    main()
