"""Matched subtraction extensions from independently witnessed parent mistakes."""
import argparse
import ast
import csv
import io
import subprocess
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from experiments import extend_replay as old, extension_scores
from experiments.contract_probe import batch_encode
from experiments.audit_signed import check_trace

fit,crossed=old.fit,old.crossed
check=old.prior.old.prior.evaluate.check_protocol
ARITH=crossed.vocab.prior.ARITH
ORIGINAL=("Calculate the {} of these two numbers.",tuple(ARITH.values()))
PAIRS=(("upper_mask","lower_mask"),("west_mask","east_mask"),
       ("green_bits","gold_bits"),("red_mask","blue_mask"))


def discovery():
    nouns="opal mica amethyst agate coral flint topaz pearl gypsum amber chalk jade".split()
    return [crossed.make(prefix+noun,*pair,"probe",ORIGINAL,ARITH)[-1]
            for i,noun in enumerate(nouns) for j,prefix in enumerate(("amount_","total_","quantity_","measure_"))
            for pair in [PAIRS[(i+j)%4]]]


def collect(a,b,arm,digest,parent,groups):
    with fit.exp.Engine(a.model,backend=b,concurrency=24,kv_bytes=96<<20) as engine:
        slot=0
        if arm!="base":
            root=dict(varied=a.source/"varied",single=a.out,multi=a.dest/"head")[arm]
            slot=engine._stage(root/"repair.slie",digest,parent)
        return {k:crossed.measure(engine,slot,v) for k,v in groups.items()}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for key in ("root","source","trial","replay","joint","out","dest"):
        p.add_argument(key,type=Path)
    p.add_argument("action",choices=("discover","fit","audit","judge",*fit.BACKENDS))
    p.add_argument("--model",type=Path,default=Path("models/qwen.gguf"))
    p.add_argument("--build",type=Path,default=Path("build"))
    a=p.parse_args()
    spec,rows,history,new=old.design(a)
    single=check(spec,a.out,a.model)
    if old.judge(a,spec,single,history,new)!=fit.read(a.out,"results") or fit.exp.lines(rows)!=(a.out/"fit.ids").read_text():
        raise ValueError("single trial changed")
    if a.action=="discover":
        a.dest.mkdir(mode=0o700)
        for b in fit.BACKENDS:
            data={arm:collect(a,b,arm,spec["varied"],fit.exp.BASE,{"probe":discovery()})["probe"]
                  for arm in ("base","varied")}
            fit.exp.save(a.dest/(b+"_probe.json"),dict(backend=b,parent=spec["varied"],
                         tasks=[vars(t) for t in discovery()],entries=data))
            print(b,[k for k,r in data["base"]["rows"].items() if r["ok"] and not data["varied"]["rows"][k]["ok"]],flush=True)
        return
    execute(a,spec,rows,old.groups("extended",history,new),single)


def panels():
    groups={}
    for i,noun in enumerate("elm willow hazel pine ash poplar birch maple".split()):
        for changed,pair in enumerate((PAIRS[i%4],(("north_mask","south_mask"),("pink_bits","gray_bits"))[i%2])):
            for variant,rules in enumerate((ORIGINAL,("Return {}.",("the sum","the product","the first argument minus the second")))):
                k=("same","wording","operands","both")[2*changed+variant]
                groups.setdefault(k,[]).extend(crossed.make("amount_"+noun,*pair,k,rules,ARITH))
            k=("bits","changed_bits")[changed]
            groups.setdefault(k,[]).extend(crossed.make("derive_"+noun,*pair,k,crossed.CHANGED["flags"]))
    return groups


def witnesses(a,tasks=None):
    if tasks is None:
        tasks=discovery()
    data=[]
    for b in fit.BACKENDS:
        d=fit.read(a.dest,b+"_probe")
        if d["backend"]!=b or d["parent"]!=fit.read(a.source/"varied","fit")["adapter_id"] or d["tasks"]!=[vars(t) for t in tasks]:
            raise ValueError("wrong probe")
        for entry in d["entries"].values():
            verify(tasks,entry)
        data.append(d["entries"])
    selected={}
    for t in tasks:
        traces=[]
        for entry in data:
            for arm,op in (("base","-"),("varied","^")):
                row=entry[arm]["rows"][t.name]
                events=entry[arm]["traces"][t.name]
                check_trace(row,events)
                if row["ended"] and row["line"]==f" {t.left} {op} {t.right}":
                    traces.append(events)
        if len(traces)==4 and traces[:2]==traces[2:]:
            selected[t.name]=(t,traces[0])
    if len(selected)<2:
        raise ValueError("insufficient matched witnesses")
    text={k:t.prompt+b"".join(bytes.fromhex(p) for _,p,_ in events).decode()
          for k,(t,events) in selected.items()}
    ids=batch_encode(a.build,a.model,[t.prompt for t,_ in selected.values()]+list(text.values()))
    rows=[]
    for k,(t,events) in selected.items():
        prompt=ids[t.prompt]
        if ids[text[k]]!=prompt+[e[0] for e in events] or text[k].split("\n    return")[-1] not in (
                f" {t.left} - {t.right}\n",f" {t.left} - {t.right}\n\n"):
            raise ValueError("target bytes changed")
        rows.append([len(prompt),*ids[text[k]]])
    parent=fit.read(a.source/"varied","fit")["adapter_id"]
    misses={k:{} for k in selected}
    for mode,flags in (("q8",[]),("float",["--float-body","--float-output"])):
        cmd=[a.build/"slie","explain-sequences",a.model,*flags,a.source/"varied"/"repair.slie"]
        raw=subprocess.check_output(cmd,input=fit.exp.lines(rows),text=True,timeout=300)
        events=iter(csv.DictReader(io.StringIO(raw),delimiter="\t"))
        for i,(name,row) in enumerate(zip(selected,rows,strict=True)):
            failures=[]
            for pos in range(row[0],len(row)-1):
                for arm in ("base",parent):
                    r=next(events)
                    if (r["adapter"],int(r["row"]),int(r["position"]),int(r["target"]))!=(arm,i,pos,row[pos+1]):
                        raise ValueError("unmatched explanation")
                    if arm==parent and int(r["predicted"])!=row[pos+1]:
                        failures.append([row[pos+1],int(r["predicted"])])
            misses[name][mode]=failures
        if next(events,None) is not None:
            raise ValueError("extra explanation")
    keys=[k for k,v in misses.items() if isolated(v)]
    if not keys:
        raise ValueError("no isolated correction")
    return keys,[r for k,r in zip(selected,rows,strict=True) if k in keys],misses


def isolated(misses):
    return misses=={"q8":[[481,6306]],"float":[[481,6306]]}


def design(a,spec,rows,history,single):
    names,extra,misses=witnesses(a)
    tests=panels()
    previous={t.prompt.split("(")[0] for t in sum(history.values(),[])}
    probes={t.prompt.split("(")[0] for t in discovery()}
    tasks=sum(tests.values(),[])
    if len(probes)!=48 or previous & probes or len({t.prompt for t in tasks})!=144 or any(t.prompt.split("(")[0] in previous|probes for t in tasks):
        raise ValueError("panel collision")
    protocol=dict(model=spec["model"],varied=spec["varied"],single=single,release=False,
                  misses=misses,repairs=[spec["repair"],*names],protected=len(rows)-1,
                  policy="Recover all repairs, retain all prior successes, improve subtraction and complete arithmetic triples over single in each cell on both devices.",
                  tests={k:[vars(t) for t in v] for k,v in tests.items()})
    return protocol,[rows[0],*extra,*rows[1:]],tests


def train_checked(a,protocol,training):
    head=a.dest/"head"
    count=len(protocol["repairs"])
    if a.action in ("fit","audit"):
        print(protocol["repairs"],flush=True)
        old.train(argparse.Namespace(**{**vars(a),"out":head}),protocol,training,count)
    digest=check(protocol,head,a.model)
    if fit.exp.lines(training)!=(head/"fit.ids").read_text():
        raise ValueError("changed inputs")
    if a.action in ("fit","audit"):
        scores=extension_scores.inspect(argparse.Namespace(parent=a.source/"varied"/"repair.slie",
                    child=head/"repair.slie",inputs=head/"fit.ids",cli=a.build/"slie",model=a.model,repairs=count))
        print(scores,flush=True)
        if scores["added"]!=[481] or any(v["changed_repair_winners"]!=count for v in scores["precision"].values()):
            raise ValueError("unexpected correction")
        if a.action=="fit":
            fit.exp.save(head/"scores.json",scores)
        elif scores!=fit.read(head,"scores"):
            raise ValueError("score drift")
    return digest


def execute(a,spec,rows,history,single):
    protocol,training,tests=design(a,spec,rows,history,single)
    digest=train_checked(a,protocol,training)
    if a.action!="fit":
        compare(a,history,tests,protocol,digest)


def compare(a,history,tests,protocol,digest):
    heads=dict(base=fit.exp.BASE,varied=protocol["varied"],single=protocol["single"],multi=digest)
    if a.action in fit.BACKENDS:
        results={}
        for arm,h in heads.items():
            groups={**tests,"probe":discovery()}
            if arm=="multi":
                groups.update({"prior_"+k:v for k,v in history.items()})
            parent=protocol["varied"] if arm in ("single","multi") else fit.exp.BASE
            results[arm]=collect(a,a.action,arm,h,parent,groups)
            print(a.action,arm,"done",flush=True)
        fit.exp.save(a.dest/(a.action+".json"),dict(heads=heads,backend=a.action,entries=results))
        return
    return decision(a,history,tests,protocol,heads)


def decision(a,history,tests,protocol,heads):
    reports={b:judge(a,b,history,tests,protocol,heads) for b in fit.BACKENDS}
    result=dict(devices=reports,release=False,passed=all(r["passed"] for r in reports.values()))
    if a.action=="judge":
        fit.exp.save(a.dest/"results.json",result)
    elif result!=fit.read(a.dest,"results"):
        raise ValueError("decision mismatch")
    if a.action=="verify":
        return result
    for b,r in reports.items():
        print(b,r["passed"],r["historical"],r["transfer"],r["lost"])


def signed(t,row):
    if t.target!="-" or not row["ended"]:
        return False
    try:
        expr=ast.parse(row["line"].strip(" \t"),mode="eval").body
    except (SyntaxError,ValueError):
        return False
    if not (isinstance(expr,ast.BinOp) and isinstance(expr.op,ast.Sub)
            and isinstance(expr.left,ast.Name) and isinstance(expr.right,ast.Name)
            and {expr.left.id,expr.right.id}=={t.left,t.right}):
        return False
    for x,y,want in ((1,3,-2),(6,3,3),(4,4,0)):
        values={t.left:x,t.right:y}
        if values[expr.left.id]-values[expr.right.id]!=want:
            return False
    return True


def verify(batch,entry):
    names={t.name for t in batch}
    if names!=entry["rows"].keys() or names!=entry["traces"].keys():
        raise ValueError("coverage mismatch")
    passed=[]
    for t in batch:
        row=entry["rows"][t.name]
        check_trace(row,entry["traces"][t.name])
        if t.target=="-":
            ok=old.prior.status(t,row)["status"]=="correct"
            if row["ok"] is not ok or ok!=signed(t,row):
                raise ValueError("subtraction disagreement")
            if ok:
                passed.append(t.name)
    return sorted(passed)


def delta(parent,child):
    result=old.contrast(parent,child)
    result["changed_failures"]=[dict(group=k,name=n,before=row["line"],after=child[k]["rows"][n]["line"])
        for k,entry in parent.items() for n,row in entry["rows"].items()
        if not row["ok"] and not child[k]["rows"][n]["ok"] and entry["traces"][n]!=child[k]["traces"][n]]
    return result


def transfer_gains(scores):
    return {k:len(scores["multi"][k]["subtraction"])>len(scores["single"][k]["subtraction"])
              and scores["multi"][k]["triples"]>scores["single"][k]["triples"]
              for k in ("same","operands","wording","both")}


def judge(a,b,history,tests,protocol,heads):
    data=fit.read(a.dest,b)
    entries=data["entries"]
    if data["backend"]!=b or data["heads"]!=heads or entries.keys()!=heads.keys():
        raise ValueError("wrong trial")
    prior=fit.read(a.out,b)
    earlier=prior["trials"]["extended"]["entries"]
    parent=old.parent_entries(a,b,prior)
    multi={k:entries["multi"]["prior_"+k] for k in history}
    metrics=crossed.scores(multi,history)
    control=fit.read(a.out,"protocol")["controls"][b]
    lost={}
    for k,v in metrics.items():
        verify(history[k],multi[k])
        before=set(control.get(k,[]))
        for arm in prior["trials"].values():
            if k in arm["metrics"]:
                before.update(arm["metrics"][k]["passed"])
        lost["prior_"+k]=sorted(before-set(v["passed"]))
    held={arm:{k:e[k] for k in tests} for arm,e in entries.items()}
    scores={arm:crossed.scores(e,tests) for arm,e in held.items()}
    probes={}
    for arm,record in entries.items():
        probes[arm]=verify(discovery(),record["probe"])
        if arm in ("base","varied") and record["probe"]!=fit.read(a.dest,b+"_probe")["entries"][arm]:
            raise ValueError("discovery replay changed")
        for k,batch in tests.items():
            scores[arm][k]["subtraction"]=verify(batch,record[k])
    for k in (*tests,"probe"):
        before=set().union(*({n for n,r in entries[arm][k]["rows"].items() if r["ok"]}
                             for arm in ("base","varied","single")))
        lost[k]=sorted(n for n in before if not entries["multi"][k]["rows"][n]["ok"])
    lost={k:v for k,v in lost.items() if v}
    transfer=transfer_gains(scores)
    repaired=set(protocol["repairs"])<=set(probes["multi"]).union(metrics["old_math"]["passed"])
    historical=dict(parent=delta(parent,multi),single=delta(earlier,multi))
    passed=not lost and repaired and all(transfer.values()) and not historical["parent"]["losses"]
    return dict(historical=historical,transfer=transfer,lost=lost,repaired=repaired,passed=passed,
                scores=scores,probes=probes,fresh={arm:delta(held[arm],held["multi"]) for arm in ("single","varied")},
                discovery={arm:delta({"probe":entries[arm]["probe"]},{"probe":entries["multi"]["probe"]})
                           for arm in ("single","varied")})


if __name__=="__main__":
    main()
