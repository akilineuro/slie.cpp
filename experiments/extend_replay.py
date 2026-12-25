"""Test incremental repair of subtraction with a frozen learned bitwise head."""
import argparse
import hashlib
from pathlib import Path
import subprocess
import sys
import tempfile

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from experiments import joint_replay as prior
from experiments.fallback_tasks import queries

fit,crossed=prior.fit,prior.crossed
ARMS=(*prior.ARMS,"extended")
POLICY=("Offline only. Preserve all prior successes on diagnostic and new panels, recover "
        "the subtraction and all learned repairs, and beat base on both answers and complete "
        "triples in each fresh bitwise group on CPU and Metal. No hints or retries.")


def fresh():
    tasks={}
    for k,batch in prior.fresh().items():
        tasks[k]=[]
        for i,noun in enumerate(("cedar","spruce","larch","juniper")):
            fn=("combine_" if k!="math" else "measure_")+noun
            group=batch[3*i:3*i+3]
            if k in ("wording","both"):
                t=group[0]
                rules=("Keep a bit when it is set in {}.",
                       ("exactly one argument","both arguments","at least one argument"))
                tasks[k]+=crossed.make(fn,t.left,t.right,k,rules)
            else:
                tasks[k]+=[prior.old.prior.rename(t,fn) for t in group]
    return tasks


def design(a):
    spec,rows,panels,holdout=prior.design(a)
    digest=prior.old.prior.evaluate.check_protocol(spec,a.joint,a.model)
    result=prior.judge(a.joint,spec,digest,panels,holdout)
    if result!=fit.read(a.joint,"results") or fit.exp.lines(rows)!=(a.joint/"fit.ids").read_text():
        raise ValueError("joint source changed")
    records={b:fit.read(a.joint,b)["trials"] for b in fit.BACKENDS}
    added=[]
    for key,batch in holdout.items():
        if key=="math":
            continue
        for t,q in zip(batch,queries({key:batch}),strict=True):
            answers,failed=[],[]
            for record in records.values():
                history=record["varied"]["entries"]["fresh_"+key]["rows"][t.name]
                latest=record["joint"]["entries"]["fresh_"+key]["rows"][t.name]
                if history["ok"]:
                    answers.append(history)
                    if not latest["ok"]:
                        failed.append(latest)
            if failed:
                added.append((t,prior.verified(t,q,answers,failed)))
    if len(added)!=3:
        raise ValueError("expected three independent learned witnesses")
    # Joint input consists of eight repairs, two learned controls, sixteen
    # frozen successes and the single verified subtraction guard, in order.
    if fit.exp.lines(rows[:8]+rows[10:-1])!=(a.source/"varied"/"fit.ids").read_text():
        raise ValueError("parent inputs changed")
    # Preserve the actual successful stop piece. Normalizing two newlines
    # to one would ask the extension to repair a token the parent already owns.
    traces=[fit.read(a.trial,b)["trials"]["base"]["entries"]["math"]["traces"][spec["subtraction"]]
            for b in fit.BACKENDS]
    if traces[0]!=traces[1] or bytes.fromhex(traces[0][-1][1])!=b"\n\n":
        raise ValueError("subtraction stop disagreement")
    observed=[r[0] for r in traces[0]]
    repair=rows[-1]
    if observed[:-1]!=repair[1+repair[0]:-1]:
        raise ValueError("subtraction trace changed")
    training=[repair[:1+repair[0]]+observed,*rows[:-1],*fit.encode_examples(added,a.build,a.model)]
    history=prior.groups("joint",panels,holdout)
    controls={}
    for b,record in records.items():
        controls[b]={}
        for key in history:
            previous=set(spec["controls"][b].get(key,[]))
            for arm in record.values():
                if key in arm["metrics"]:
                    previous.update(arm["metrics"][key]["passed"])
            controls[b][key]=sorted(previous)
    new=fresh()
    existing={t.prompt.splitlines()[0] for t in sum(history.values(),[])}
    tests=sum(new.values(),[])
    if len({t.prompt for t in tests})!=60 or any(t.prompt.splitlines()[0] in existing for t in tests):
        raise ValueError("holdout collision")
    protocol=dict(policy=POLICY,model=spec["model"],varied=spec["varied"],protected=spec["protected"],
                  joint=digest,release=False,controls=controls,repair=spec["subtraction"],
                  learned=[*spec["repairs"],*(t.name for t,_ in added)],
                  panels={k:[vars(t) for t in v] for k,v in {**history,**{"new_"+k:v for k,v in new.items()}}.items()})
    return protocol,training,history,new


def train(a,protocol,rows,repairs=1,*,added_rank=1):
    if not 1<=repairs<len(rows):
        raise ValueError('invalid repair split')
    payload=fit.exp.lines(rows)
    with tempfile.TemporaryDirectory() as tmp:
        out=Path(tmp)/"repair.slie"
        command=[a.build/"slie-fit",a.model,out,"--extend-sequence","--parent",a.source/"varied"/"repair.slie",
                 "--dual-precision","--protect-last",str(len(rows)-repairs),"--recompute-logits"]
        log=subprocess.check_output(command,input=payload,text=True,timeout=900)
        stats=dict(line.split("\t") for line in log.splitlines())
        blob=out.read_bytes()
    count=lambda seq:2*sum(len(row)-row[0]-1 for row in seq)
    if (not 0<=float(stats["training_nll"])<float(stats["initial_nll"])
            or stats["parent_id"]!=protocol["varied"] or stats["added_rank"]!=str(added_rank)
            or stats["sequence_rank"]!=str(3+added_rank) or int(stats["targets"])!=count(rows[:repairs])
            or int(stats["protected_targets"])!=count(rows[repairs:]) or int(stats["guarded_targets"])!=count(rows[repairs:])
            or float(stats["max_protected_logit_drift"])!=0 or not float(stats["min_guard_margin"])>=.99999
            or blob[24:56].hex()!=protocol["model"] or blob[88:120].hex()!=protocol["varied"]
            or hashlib.sha256(blob[:-32]).digest()!=blob[-32:] or blob[-32:].hex()!=stats["adapter_id"]):
        raise ValueError("invalid extension")
    if a.action=="fit":
        a.out.mkdir(mode=0o700,exist_ok=False)
        fit.exp.save(a.out/"protocol.json",protocol)
        fit.exp.save(a.out/"fit.json",stats)
        (a.out/"fit.ids").write_text(payload)
        with (a.out/"repair.slie").open("xb") as f:
            f.write(blob)
        (a.out/"repair.slie").chmod(0o600)
    elif (fit.read(a.out,"fit")!=stats or (a.out/"fit.ids").read_text()!=payload
          or (a.out/"repair.slie").read_bytes()!=blob):
        raise ValueError("refit changed")
    print(stats,flush=True)


def groups(arm,history,new):
    return {**(history if arm=="extended" else {}),**{"new_"+k:v for k,v in new.items()}}


def run(a,spec,digest,history,new):
    trials={}
    for arm in ARMS:
        with fit.exp.Engine(a.model,backend=a.action,concurrency=24,kv_bytes=96<<20) as engine:
            slot=0
            if arm!="base":
                root=dict(varied=a.source/"varied",protected=a.replay,joint=a.joint,extended=a.out)[arm]
                expected=digest if arm=="extended" else spec[arm]
                slot=engine._stage(root/"repair.slie",expected,spec["varied"] if arm=="extended" else fit.exp.BASE)
            tasks=groups(arm,history,new)
            entries={k:crossed.measure(engine,slot,v) for k,v in tasks.items()}
            metrics=crossed.scores(entries,tasks)
            trials[arm]=dict(entries=entries,metrics=metrics)
            print(a.action,arm,{k:(v["correct"],v["triples"]) for k,v in metrics.items()},flush=True)
    fit.exp.save(a.out/(a.action+".json"),dict(backend=a.action,head=digest,release=False,trials=trials))


def decide(metrics,controls,history,new,spec):
    candidate=metrics["extended"]
    losses={k:sorted(set(names)-set(candidate[k]["passed"])) for k,names in controls.items()}
    gains={}
    for k in new:
        key="new_"+k
        before=set().union(*(metrics[arm][key]["passed"] for arm in ARMS[:-1]))
        losses[key]=sorted(before-set(candidate[key]["passed"]))
        if k in crossed.CELLS:
            gains[k]=all(candidate[key][m]>metrics["base"][key][m] for m in ("correct","triples"))
    learned={name for k in history for name in candidate[k]["passed"]}
    recovered={name:name in learned for name in [spec["repair"],*spec["learned"]]}
    training=all(candidate[k]["correct"]==len(history[k]) for k in ("old_source","old_added"))
    passed=training and all(recovered.values()) and not any(losses.values()) and all(gains.values())
    return dict(recovered=recovered,training=training,gains=gains,losses=losses,passed=passed)


def contrast(parent,child):
    if set(parent)!=set(child):
        raise ValueError("incomplete parent comparison")
    changed=[]
    gains=[]
    losses=[]
    count=0
    for group,entry in parent.items():
        current=child[group]
        if entry["rows"].keys()!=current["rows"].keys():
            raise ValueError("unmatched parent prompts")
        for name,answer in entry["rows"].items():
            count+=1
            if answer["ok"]!=current["rows"][name]["ok"]:
                (losses if answer["ok"] else gains).append(name)
            if entry["traces"][name]!=current["traces"][name]:
                changed.append(name)
    return dict(count=count,changed=sorted(changed),gains=sorted(gains),losses=sorted(losses))


def parent_entries(a,backend,data):
    original=fit.read(a.source/"varied",backend)["trials"]["trained"]["entries"]
    earlier=fit.read(a.trial,backend)["trials"]["varied"]["entries"]
    return {**{"old_"+k:original[k] for k in ("source","added")},
            **{"old_"+k:v for k,v in earlier.items()},
            **fit.read(a.replay,backend)["trials"]["varied"]["entries"],
            **fit.read(a.joint,backend)["trials"]["varied"]["entries"],
            **data["trials"]["varied"]["entries"]}


def judge(a,spec,digest,history,new):
    out=a.out
    devices={}
    for backend in fit.BACKENDS:
        data=fit.read(out,backend)
        if (data["backend"]!=backend or data["head"]!=digest or data["release"] is not False
                or set(data["trials"])!=set(ARMS)):
            raise ValueError("trial identity mismatch")
        metrics={}
        for arm,record in data["trials"].items():
            tasks=groups(arm,history,new)
            metrics[arm]=crossed.scores(record["entries"],tasks)
            if metrics[arm]!=record["metrics"]:
                raise ValueError("score mismatch")
        outcome=decide(metrics,spec["controls"][backend],history,new,spec)
        parent=parent_entries(a,backend,data)
        outcome["parent"]=contrast(parent,data["trials"]["extended"]["entries"])
        outcome["passed"] &= not outcome["parent"]["losses"]
        devices[backend]=outcome
    return dict(devices=devices,passed=all(d["passed"] for d in devices.values()),release=False)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for key in ("root","source","trial","replay","joint","out"):
        p.add_argument(key,type=Path)
    p.add_argument("action",choices=("fit","audit","judge",*fit.BACKENDS))
    p.add_argument("--model",type=Path,default=Path("models/qwen.gguf"))
    p.add_argument("--build",type=Path,default=Path("build"))
    a=p.parse_args()
    spec,rows,history,new=design(a)
    if a.action in ("fit","audit"):
        train(a,spec,rows)
    digest=prior.old.prior.evaluate.check_protocol(spec,a.out,a.model)
    if a.action in fit.BACKENDS:
        run(a,spec,digest,history,new)
    if a.action in ("judge","audit"):
        report=judge(a,spec,digest,history,new)
        if a.action=="judge":
            fit.exp.save(a.out/"results.json",report)
        elif fit.read(a.out,"results")!=report:
            raise ValueError("decision changed")
        print(report)


if __name__=="__main__":
    main()
