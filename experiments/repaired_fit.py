"""Fit a private head on independently checked, cross-backend retrieval repairs."""
import argparse
import hashlib
from pathlib import Path
import subprocess
import sys
import tempfile

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from experiments.fallback_audit import judge, batch_encode, status
from experiments.fallback_trial import BACKENDS, banks, queries, exp, read, assess, vocab
from experiments.fallback_tasks import CHANGED, make

GATE=("Require all four repairs and all eight replay examples, no lost frozen successes, and more "
      "correct answers and complete triples in each transfer group on both backends. Offline only.")


def training(root):
    report=read(root,"results")
    records=[read(root,b) for b in BACKENDS]
    tasks=banks()
    public=queries(tasks)
    grading=sum(tasks.values(),[])
    accepted=[]
    labels=[group for group,rows in tasks.items() for _ in rows]
    for i,q in enumerate(public):
        group=labels[i]
        if all(q.name in report["backends"][b]["groups"][group]["retrieval"]["gained"] for b in BACKENDS):
            accepted.append(i)
    siblings=[j for i in accepted for j in range(i//3*3,i//3*3+3) if j!=i]
    if len(accepted)!=4 or len(set(siblings))!=8:
        raise ValueError("unexpected repair count or overlap")
    examples=[]
    for i in accepted+siblings:
        q=public[i]
        kind="retrieval" if i in accepted else "base"
        answers=[r["batches"][i//12][kind]["rows"][q.name] for r in records]
        if any(assess(q,r)!="pass" or status(grading[i],r)["status"]!="correct"
               or r["line"]!=answers[0]["line"] for r in answers):
            raise ValueError("unverified training continuation")
        if i in accepted and any(assess(q,r["batches"][i//12]["base"]["rows"][q.name])!="fail"
                                 for r in records):
            raise ValueError("missing witnessed failure")
        examples.append((grading[i],answers[0]["line"]+"\n"))
    return examples


def panels(root):
    examples=training(root)
    grouped=sorted((t for t,_ in examples),key=lambda t:t.name)
    result={"source":grouped,"renamed":[],"operands":[],"phrasing":[],"math":[]}
    for i,(x,y) in enumerate((("west_mask","east_mask"),("green_bits","gold_bits"))*2):
        rules=vocab.TRAIN["flags"] if i<2 else CHANGED["flags"]
        u,v=(("north_word","south_word"),("alpha_bits","beta_bits"),
             ("top_mask","bottom_mask"),("start_vector","end_vector"))[i]
        for group,fn,a,b,rule in (
            ("renamed","tag_"+("mauve","umber","teal","ochre")[i],x,y,rules),
            ("operands","label_"+("volta","dune","mural","quill")[i],u,v,rules),
            ("phrasing","report_"+("awning","hinge","lever","spoke")[i],u,v,
             ("Produce a mask retaining the flags {}.",vocab.TRAIN["flags"][1]))):
            result[group]+=make(fn,a,b,group,rule)
        result["math"]+=make("tally_"+("heron","crane","gull","tern")[i],u,v,"math",
            ("Calculate the {} of these two numbers.",tuple(vocab.prior.ARITH.values())),vocab.prior.ARITH)
    old={q.prompt.splitlines()[0] for q in queries(banks())}
    fresh=sum(list(result.values())[1:],[])
    if (len({t.prompt for t in fresh})!=48 or
            len({t.prompt.splitlines()[0] for t in fresh}-old)!=16):
        raise ValueError("unseen signature overlap")
    return result


def plan(root):
    return dict(model=read(root,"protocol")["model"],policy=GATE,release=False,
                train=[dict(name=t.name,answer=answer) for t,answer in training(root)],
                panels={k:[dict(name=t.name,prompt=t.prompt,target=t.target) for t in batch]
                        for k,batch in panels(root).items()})


def fit(parent,root,out,model,build,audit):
    if judge(parent,root,model,build)!=read(root,"results"):
        raise ValueError("source audit failed")
    spec=plan(root)
    rows=encode_examples(training(root),build,model)
    fit_rows(spec,rows,4,out,model,build,audit)


def encode_examples(tasks,build,model):
    encoded=batch_encode(build,model,[s for t,line in tasks for s in (t.prompt,t.prompt+line)])
    rows=[]
    for t,line in tasks:
        prompt=encoded[t.prompt]
        answer=encoded[t.prompt+line]
        if answer[:len(prompt)]!=prompt:
            raise ValueError("token boundary changed")
        rows.append([len(prompt),*answer])
    return rows


def fit_rows(spec,rows,changes,out,model,build,audit):
    if not 0<changes<len(rows):
        raise ValueError("require repairs and protected examples")
    payload=exp.lines(rows)
    if not audit:
        out.mkdir(exist_ok=False)
        exp.save(out/"protocol.json",spec)
        with (out/"fit.ids").open("x") as f:
            f.write(payload)
    elif read(out,"protocol")!=spec or (out/"fit.ids").read_text()!=payload:
        raise ValueError("changed training protocol")
    with tempfile.TemporaryDirectory() as tmp:
        path=Path(tmp)/"repair.slie"
        log=subprocess.check_output([build/"slie-fit",model,path,"--sequence-margin","--dual-precision",
                                     "--protect-last",str(len(rows)-changes),"--recompute-logits"],
                                    input=payload,text=True,timeout=900)
        blob=path.read_bytes()
    stats=dict(line.split("\t") for line in log.splitlines())
    def count(rows):
        return 2*sum(len(r)-1-r[0] for r in rows)
    if (int(stats["targets"])!=count(rows[:changes]) or int(stats["protected_targets"])!=count(rows[changes:])
            or int(stats["guarded_targets"])!=count(rows[changes:]) or stats["parent_id"]!=exp.BASE
            or not 0<=float(stats["training_nll"])<float(stats["initial_nll"])
            or float(stats["max_protected_logit_drift"])!=0 or not float(stats["min_guard_margin"])>=.99999
            or blob[24:56].hex()!=spec["model"] or blob[-32:].hex()!=stats["adapter_id"]
            or hashlib.sha256(blob[:-32]).digest()!=blob[-32:]):
        raise ValueError("fit failed validation")
    if audit:
        if (out/"repair.slie").read_bytes()!=blob or read(out,"fit")!=stats:
            raise ValueError("fit reproduction failed")
    else:
        with (out/"repair.slie").open("xb") as f:
            f.write(blob)
        exp.save(out/"fit.json",stats)
    print(stats)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ("parent","root","out"):
        parser.add_argument(name,type=Path)
    parser.add_argument("--model",type=Path,default=Path("models/qwen.gguf"))
    parser.add_argument("--build",type=Path,default=Path("build"))
    parser.add_argument("--audit",action="store_true")
    fit(**vars(parser.parse_args()))
