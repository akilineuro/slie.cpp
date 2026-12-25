"""Check signed trial outputs against traces, frozen fixtures and reversed replay."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import tempfile

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from experiments import confirm_signed as confirm
from experiments import signed_margin as trial
from experiments.signed_margin import read,exp


def require(condition,detail):
    if not condition:
        raise ValueError(detail)


def check_trace(row,events):
    require(events and len(events)==row["tokens"],"token count")
    parts=[]
    for i,(token,piece,finish) in enumerate(events):
        require(type(token) is int and token>=0,"invalid token")
        parts.append(bytes.fromhex(piece))
        if i+1<len(events):
            require(not finish and b"\n" not in parts[-1],"early finish")
    line,end,_=b"".join(parts).partition(b"\n")
    require(line.decode(errors="replace")==row["line"] and
            row["ended"]==(bool(end) or finish=="stop"),"trace mismatch")


def audit(source,root,other,model,build):
    spec=read(root,"protocol")
    require(spec==json.loads(json.dumps(trial.plan(source,model,build))),"protocol")
    protocol=read(other,"protocol")
    require(protocol["source"]==root.name and protocol["checkpoint"]==spec["model"]
            and protocol["policy"]==spec["policy"],"confirmation protocol")
    require(protocol["groups"]=={k:[dict(name=t.name,prompt=t.prompt,target=getattr(t,"target","sum"))
            for t in group] for k,group in confirm.GROUPS.items()},"fixtures")
    for arm in trial.ARMS:
        artifact=(root/(arm+".slie")).read_bytes()
        digest=protocol["adapters"][arm]
        require(hashlib.sha256(artifact[:-32]).digest()==artifact[-32:]
                and artifact[-32:].hex()==digest==read(root,arm+"-fit")["adapter_id"]
                and artifact[24:56].hex()==spec["model"],"adapter")
    blob=confirm.ablate(root/"signed.slie",protocol["adapters"]["signed"],spec["suppress"])
    require(blob[-32:].hex()==protocol["ablation"],"ablation")
    new={t.name for t in trial.NEW}
    selected=set(spec["replay"]).union(*spec["training"].values())
    for path in (other,root):
        data={}
        for b in ("metal","cpu"):
            rows=data[b]=read(path,b)
            traces=read(path,b+"-traces")
            require(set(traces)==set(rows),"trace versions")
            if path==root:
                require({n:rows["base"][n] for n in trial.old.CASES}==read(source,b)["base"],"cached base")
                replay=read(root,b+"-reverse")
                require(set(replay)==set(rows),"replay versions")
                for arm,events in replay.items():
                    require(set(events)==(new if arm=="base" else new|selected),"replay coverage")
                    require(all(traces[arm][n]==v for n,v in events.items()),"replay mismatch")
            for arm,events in traces.items():
                expected=new if path==root and arm=="base" else set(rows[arm])
                require(set(events)==expected,"trace coverage")
                for name,items in events.items():
                    check_trace(rows[arm][name],items)
            print(path.name,b,sum(map(len,traces.values())),"traces checked",flush=True)
        scores=read(path,"scores")
        result=trial.decide(data,scores,spec["training"]) if path==root else confirm.judge(data,scores)
        require(result==read(path,"results"),"decision")
    with tempfile.TemporaryDirectory() as tmp:
        file=Path(tmp)/"ablation.slie"
        file.write_bytes(blob)
        for b in data:
            with exp.Engine(model,backend=b,concurrency=24,kv_bytes=96<<20) as engine:
                slot=engine._stage(file,blob[-32:].hex(),exp.BASE)
                rows,_=confirm.measure(engine,slot,trial.NEW)
            for g in trial.BANKS:
                tasks=trial.GROUPS[g]
                print(b,g,"correct with suppression disabled",
                      sum(trial.prove(t,rows[t.name])["status"]=="correct" for t in tasks))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    for key in ("source","trial","confirmation"):
        parser.add_argument(key,type=Path)
    args=parser.parse_args()
    audit(args.source,args.trial,args.confirmation,Path("models/qwen.gguf"),Path("build"))
