"""Fit verified count failures, then test length transfer and downstream generation."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import subprocess
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from experiments import range_length as t,range_count as prompts,range_length_eval as ev

FRESH=tuple((i,n) for i in (402,409,416,487,491,498,590,599) for n in (1,8,20,21,2,19))
GROUPS=("seen","starts","lengths")
ZERO="0"*64


def split(rows):
    train=[]
    replay=[]
    for k,c in enumerate(t.CASES):
        expected=len(range(c[0],c[0]+c[1]))
        predictions=[t.count_value(rows[b][k]) for b in t.BACKENDS]
        if None in predictions or len({p==expected for p in predictions})!=1:
            raise ValueError("unresolved target")
        (replay if predictions[0]==expected else train).append(c)
    if not train or not replay:
        raise ValueError("need repairs and retention")
    return train,replay


def design(a):
    previous=t.protocol(a)
    rows={b:ev.load(a,previous,b,True)["base"]["bare"] for b in t.BACKENDS}
    train,replay=split(rows)
    if (len(set(FRESH+t.CASES))!=80 or set(i for i,n in FRESH)&set(i for i,n in t.CASES)
            or len(train)!=24 or len(replay)!=8):
        raise ValueError("unexpected case split")
    capture={"capture":"metal-bf16-v1"} if a.metal_capture else {}
    return dict(model=previous["model"],train=train,replay=replay,fresh=FRESH,**capture,
                rule="repair all witnessed counts, retain every prior success and gain on new starts "
                     "and unseen lengths on each device without losses on downstream lists")


def encode(a,s):
    examples=s["train"]+s["replay"]
    texts=[text for c in examples for text in (prompts.question(c,"bare"),str(c[1])+"<|im_end|>")]
    raw=subprocess.check_output(["build/slie","tokenize-batch",a.model,"--special"],
                                input="".join(text.encode().hex()+"\n" for text in texts).encode())
    ids=[list(map(int,line.split())) for line in raw.splitlines()]
    payload=[]
    for c,x,y in zip(examples,ids[::2],ids[1::2],strict=True):
        if not x or y!=[*(15+int(d) for d in str(c[1])),151645]:
            raise ValueError("unexpected count tokens")
        payload.append(" ".join(map(str,[len(x),*x,*y]))+"\n")
    return "".join(payload).encode()


def fit(a,s):
    data=encode(a,s)
    a.dest.mkdir(parents=True)
    (a.dest/"protocol.json").write_text(json.dumps(s))
    (a.dest/"input.txt").write_bytes(data)
    options=["--metal-bf16-capture"] if a.metal_capture else []
    raw=subprocess.check_output(["build/slie-fit",a.model,a.dest/"count.slie","--sequence-margin",*options,
                                 "--dual-precision","--recompute-logits","--protect-last",str(len(s["replay"]))],
                                input=data)
    stats=dict(line.split("\t") for line in raw.decode().splitlines())
    (a.dest/"fit.json").write_text(json.dumps(stats))
    print(stats,flush=True)


def args():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("--model",type=Path,default=Path("models/qwen.gguf"))
    p.add_argument("--tenth",type=Path,default=Path("runs/digits/full"))
    p.add_argument("--action",choices=("fit","audit",*t.BACKENDS),required=True)
    p.add_argument("--metal-capture",action="store_true")
    a=p.parse_args()
    a.out=a.root/"full"
    a.count=a.root/"count"
    a.dest=a.root/("metal-learner" if a.metal_capture else "learner")
    return a


def check(a,s):
    data=encode(a,s)
    blob=(a.dest/"count.slie").read_bytes()
    stats=t.read(a.dest/"fit.json")
    replay=len(s["replay"])
    prefix=f"project-v1/{replay}/dual-q8-float-v1/positive-v1/sequence-margin-v1/gap0.25/guard1/sweeps1024\n"
    digest=hashlib.sha256(prefix.encode()+data).hexdigest()
    if a.metal_capture:
        digest=hashlib.sha256(f"metal-bf16-capture-v1/{digest}".encode()).hexdigest()
    if stats.get("metal_bf16_capture")!=("1" if a.metal_capture else None):
        raise ValueError("wrong capture mode")
    if stats.get("active_qr")=="1":
        revision=2 if int(stats.get("max_qr_passes",32))>32 else 1
        digest=hashlib.sha256(f"active-qr-v{revision}/{digest}".encode()).hexdigest()
    def targets(cases):
        return str((3 if a.metal_capture else 2)*sum(len(str(n))+1 for _,n in cases))
    rank=int(stats["sequence_rank"])
    expected=dict(recipe_id=digest,adapter_id=blob[-32:].hex(),parent_id=ZERO,dual_precision="1",
                  positive_margin="1",examples=str(len(s["train"])+replay),targets=targets(s["train"]),
                  protected_targets=targets(s["replay"]),guarded_targets=targets(s["replay"]))
    if (t.read(a.dest/"protocol.json")!=json.loads(json.dumps(s)) or (a.dest/"input.txt").read_bytes()!=data
            or any(stats.get(k)!=v for k,v in expected.items())
            or not 0<float(stats["training_nll"])<float(stats["initial_nll"])<math.inf
            or not 0<=float(stats["max_protected_logit_drift"])<=1e-5
            or not .99999<=float(stats["min_guard_margin"])<math.inf
            or not 1<=rank<=32 or int.from_bytes(blob[16:20],"little")!=rank
            or blob[:8]!=b"SLIEPOS2" or blob[56:88].hex()!=digest or blob[88:120]!=bytes(32)
            or hashlib.sha256(blob[:-32]).digest()!=blob[-32:]):
        raise ValueError("invalid count fit")
    return stats


def collect(a,stats):
    b=a.action
    root=a.dest/b
    root.mkdir()
    prefix=t.r.chat_prompt([dict(role="system",content=t.r.SYSTEM)],generation=False)
    with t.r.Engine(a.model,backend=b,kv_format="bf16" if b=="metal" else "fp32",
                    public_prefix=prefix,public_prefix_special=True,slots=4096,concurrency=16) as engine:
        child=engine._stage(a.dest/"count.slie",stats["adapter_id"],ZERO)
        for name,version in (("base",0),("learned",child)):
            rows=t.collect(engine,version,"bare",None,12,prompts.question,t.CASES+FRESH)
            (root/f"{name}-counts.json").write_text(json.dumps(rows))
            print(b,name,"counts",sum(t.count_value(r)==n for r,(_,n) in zip(rows,t.CASES+FRESH)),flush=True)
            lists=t.collect(engine,0,"using_bare",rows[len(t.CASES):],128,prompts.question,FRESH)
            (root/f"{name}-lists.json").write_text(json.dumps(lists))
            print(b,name,"lists",sum(ev.judged(r,*c)[0] for c,r in zip(FRESH,lists)),flush=True)
        if not engine._retire(child):
            raise RuntimeError("retire failed")
        st=engine.stats()
        if st["active"] or st["queued"] or st["resident"]!=64 or st["reserved"]!=64:
            raise RuntimeError("leaked KV pages")
    (root/"manifest.json").write_text(json.dumps({p.name:t.fingerprint(p) for p in root.glob("*.json")}))


if __name__=="__main__":
    a=args()
    s=design(a)
    if a.action=="fit":
        fit(a,s)
    stats=check(a,s)
    if a.action in t.BACKENDS:
        collect(a,stats)
    elif a.action=="audit":
        from experiments.range_count_eval import audit
        print(json.dumps(audit(a,s),indent=2))
