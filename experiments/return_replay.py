"""Controlled replay after seven synthetic return-line failures. Offline only."""
from pathlib import Path
import json
import subprocess
import sys
from time import monotonic

import return_divergence as d
from return_repair import c,t,r,check,BUILD,MODEL,development,reserve,VALUES,verified
from audit_return_repair import literal

PRIOR = Path("runs/paired-constants-01")
SHORT = Path("runs/constant-returns-01")
OLD = Path("runs/return-repair-01")
DIV = Path("runs/return-divergence-01")
ARMS = ("parent", "plain", "mixed", "distill", "redirect")
KEYS = ("STRIPE_SIZE", "FRAME_LIMIT")
PAIRS = ((863, 247), (1537, 6284), (247, 863))
FORMS = (*r.QUESTIONS[4:],
         "def checkpoint():\n    # Return the decimal literal corresponding to {key}.\n    return",
         "def current():\n    \"\"\"Give the current {key} as an integer literal.\"\"\"\n    return")


def transfer(keys=KEYS, pairs=PAIRS, forms=FORMS):
    for pair in pairs:
        bindings = dict(zip(keys, pair, strict=True))
        for order in (keys, keys[::-1]):
            context = "".join(f"{k} = {bindings[k]}\n" for k in order)
            for key in keys:
                for form in forms:
                    yield context + form.format(key=key), bindings[key]


def banks():
    return dict(dev=[(q,n) for _,n,q in development()],
                replay=[(q,n) for _,n,q in reserve(VALUES[0])],
                retain=[(q,n) for pair in VALUES[1:] for _,n,q in reserve(pair)]+list(d.fresh()),
                transfer=list(transfer()))


def plan():
    spec = d.plan(PRIOR, SHORT, OLD)
    check(json.loads((DIV/"plan.json").read_text()) == json.loads(json.dumps(spec)), "previous inputs changed")
    return dict(driver=t.digest(__file__), prior=spec, banks=banks(), arms=ARMS, epochs=20,
                bindings={str(p):t.digest(p) for p in (DIV/"reader.json", DIV/"full.json",
                          Path(__file__).with_name("audit_return_repair.py"))})


def measure(engine, slot):
    def batch(prompts):
        return [ans for i in range(0,len(prompts),24) for ans in c.measure(engine,slot,prompts[i:i+24])]
    data = {k:batch([q for q,_ in rows]) for k,rows in banks().items()}
    data["controls"] = batch(t.controls())
    values = dict(zip(t.NAMES, t.PAIRS[1]))
    data["prose"] = batch(["".join(f"{k} = {values[k]}\n" for k in order)+q for order,_,q in t.prompts()])
    return data


def fit(out, parent, arm, repairs, replay):
    rows = repairs if arm=="plain" else repairs+replay
    text = "".join(s.encode().hex()+"\n" for q,a in rows for s in (q,q+a))
    raw = subprocess.check_output([BUILD/"slie","tokenize-batch",MODEL],input=text,text=True,timeout=60)
    tokens = [line.split() for line in raw.splitlines()]
    check(len(tokens)==len(rows)*2,"tokenization")
    payload = ""
    for q,full in zip(tokens[::2],tokens[1::2],strict=True):
        check(q and len(full)>len(q) and full[:len(q)]==q,"prefix")
        payload += str(len(q))+" "+" ".join(full)+"\n"
    path = out/f"{arm}.slie"
    command = [BUILD/"slie-fit",MODEL,path,"--parent",parent,"--epochs","20"]
    if arm in ("distill","redirect"):
        command.extend(["--distill-last",str(len(replay))])
    if arm=="redirect":
        command.append("--redirect")
    start=monotonic()
    run=subprocess.run(command,input=payload,text=True,capture_output=True,timeout=240)
    if run.returncode:
        check(not path.exists() and "no training improvement" in run.stderr,run.stderr)
        return None,dict(rejected=True)
    report=dict(line.split("\t",1) for line in run.stdout.splitlines())
    report.update(seconds=monotonic()-start, size=path.stat().st_size)
    return path,report


def run(out):
    spec=plan()
    out.mkdir(mode=0o700,exist_ok=False)
    (out/"plan.json").write_text(json.dumps(spec))
    with c.Engine(MODEL,backend="metal",slots=2048,concurrency=24) as engine:
        check(Path(engine._lib._name).samefile(BUILD/"libslie_engine.dylib"),"wrong library")
        path,parent=None,c.BASE
        for i,examples in enumerate(t.lessons()):
            path,report=c.fit(BUILD,MODEL,out,i,None,path,parent,examples=examples)
            parent=report["adapter_id"]
            check(parent==spec["prior"]["inputs"]["inputs"]["adapters"][i],"adapter drift")
        slot=engine._stage(path,parent,report["parent_id"])
        original=measure(engine,slot)
        (out/"parent.json").write_text(json.dumps(dict(fit=report,answers=original)))
        check(original["dev"]==json.loads((OLD/"reader.json").read_text())["dev"],"different failures")
        repairs=verified(development(),original["dev"])
        replay=[(q,f" {n}\n") for (q,n),answer in zip(banks()["replay"],original["replay"],strict=True)
                if literal(answer,n)]
        check(len(repairs)==7 and len(replay)==8,"unexpected training split")
        print("parent",len(repairs),len(replay),flush=True)
        for arm in ARMS[1:]:
            child,report=fit(out,path,arm,repairs,replay)
            result=dict(fit=report)
            if child:
                check(report["parent_id"]==parent,"bad ancestry")
                if arm=="plain":
                    check(report["adapter_id"]==json.loads((OLD/"fit.json").read_text())["adapter_id"],"control drift")
                active=engine._stage(child,report["adapter_id"],parent)
                result["answers"]=measure(engine,active)
                check(engine._retire(active),"child retirement")
            (out/f"{arm}.json").write_text(json.dumps(result,allow_nan=False))
            print(arm,report,flush=True)
        check(engine._retire(slot),"parent retirement")


if __name__=="__main__":
    run(Path(sys.argv[1]))
