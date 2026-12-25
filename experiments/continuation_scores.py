"""Compare all heads on the same Q8 prefixes and canonical continuations."""
import argparse
import csv
import io
import math
from pathlib import Path
import subprocess
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from experiments.continuation import groups,protocol,read,exp,continuation,batch_encode,check,examples
from experiments.continuation_eval import artifact,ARMS
from experiments.audit_alignment import check_scores


def cases(source,out,model,build):
    text,_,_=examples(source,model,build)
    if text!=(out/"fit.ids").read_text():
        raise ValueError("training row mismatch")
    rows=[list(map(int,line.split())) for line in text.splitlines()]
    banks=groups()
    extra=[t for k,ts in banks.items() if k not in ("train","replay") for t in ts]
    ids=batch_encode(build,model,[x for t in extra for x in (t.prompt,t.prompt+continuation(t))])
    for t in extra:
        prefix=ids[t.prompt]
        full=ids[t.prompt+continuation(t)]
        if full[:len(prefix)]!=prefix or not check(t,continuation(t).strip()):
            raise ValueError("unverified score target")
        rows.append([len(prefix),*full])
    return rows,[name for name,batch in banks.items() for _ in batch]


def summarize(text,rows,labels,digests):
    check_scores(text,rows,digests)
    stream=csv.DictReader(io.StringIO(text),delimiter="\t")
    result={arm:{} for arm in digests}
    for row,label in zip(rows,labels,strict=True):
        start=row[0]
        match={arm:True for arm in digests}
        for pos in range(start,len(row)-1):
            for arm in digests:
                item=next(stream)
                got=int(item["predicted"])
                if got<0:
                    raise ValueError("invalid prediction")
                ok=got==int(item["target"])
                data=result[arm].setdefault(label,dict(positions=0,hits=0,nll=0.,first=0,end=0,exact=0))
                data["positions"]+=1
                data["hits"]+=int(ok)
                data["nll"]+=float(item["nll"])
                data["first"]+=int(pos==start and ok)
                data["end"]+=int(pos==len(row)-2 and ok)
                match[arm]&=ok
        for arm in digests:
            result[arm][label]["exact"]+=int(match[arm])
    for results in result.values():
        for data in results.values():
            data["nll"]/=data["positions"]
            if not math.isfinite(data["nll"]):
                raise ValueError("invalid mean NLL")
    return result


def run(source,out,model,build,audit):
    spec=protocol(source,model)
    if spec!=read(out,"protocol"):
        raise ValueError("changed protocol")
    heads={a:artifact(source,out,a,spec) for a in ARMS[1:]}
    digests={"base":"base",**{a:d for a,(_,d) in heads.items()}}
    rows,labels=cases(source,out,model,build)
    raw=subprocess.check_output([build/"slie","compare-sequences",model,*[p for p,_ in heads.values()]],
                                input=exp.lines(rows),text=True,timeout=600)
    metrics=summarize(raw,rows,labels,digests)
    if audit:
        if raw!=(out/"teacher.tsv").read_text() or metrics!=read(out,"teacher"):
            raise ValueError("different teacher-forced results")
    else:
        with (out/"teacher.tsv").open("x") as f:
            f.write(raw)
        exp.save(out/"teacher.json",metrics)
    for arm,data in metrics.items():
        print(arm,data["train"])


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source",type=Path)
    parser.add_argument("out",type=Path)
    parser.add_argument("--model",type=Path,default=Path("models/qwen.gguf"))
    parser.add_argument("--build",type=Path,default=Path("build"))
    parser.add_argument("--audit",action="store_true")
    run(**vars(parser.parse_args()))
