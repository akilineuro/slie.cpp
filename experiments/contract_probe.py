"""Offline operator scores and frozen features for matched integer contracts."""
import argparse
import hashlib
from pathlib import Path
import subprocess
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from experiments import opening_matched as matched
from experiments.mask_constants import prove

exp,read,OPS = matched.exp,matched.read,matched.OPS
FORMS = {"plain":" ", "grouped":" ("}
NAMES = "larch sable coral barley quartz zinnia pelican slate".split()


class Unseen(matched.Neutral):
    @property
    def prompt(self):
        rule = {"^":"one input but not the other", "&":"both inputs", "|":"one or both inputs"}[self.target]
        return (f"def {self.name.split('__')[0]}({self.left}, {self.right}):\n"
                f'    """Return the integer whose set bits are precisely those set in {rule}."""\n    return')


def banks(crossed=False):
    new = [Unseen(f"derive_{noun}__{kind}_{op}",f"first_{kind}",f"second_{kind}",symbol)
           for noun in NAMES for kind in ("vector","mask") for op,symbol in OPS.items()]
    if crossed:
        return dict(names=[matched.Neutral(t.name,t.left,t.right,t.target) for t in new],
                    wording=[Unseen(t.name,t.left,t.right,t.target) for t in matched.tasks()])
    return dict(development=matched.tasks(),transfer=new)


def batch_encode(build,model,texts):
    unique = list(dict.fromkeys(texts))
    payload = "".join(text.encode().hex()+"\n" for text in unique)
    raw = subprocess.check_output([build/"slie","tokenize-batch",model],input=payload,
                                  text=True,timeout=120)
    return {text:list(map(int,line.split())) for text,line in zip(unique,raw.splitlines(),strict=True)}


def records(build,model,crossed):
    texts = [" "+op for op in OPS.values()]
    for tasks in banks(crossed).values():
        for t in tasks:
            texts.append(t.prompt)
            for form,lead in FORMS.items():
                left = t.prompt+lead+t.left
                forced = left+" "+t.target
                texts.extend((left,forced,forced+" "+t.right+(")" if form=="grouped" else "")+"\n"))
    tokens = batch_encode(build,model,texts)
    watched = {}
    for op in OPS.values():
        watched[op], = tokens[" "+op]
    if len(set(watched.values()))!=3:
        raise ValueError("operator collision")
    result = []
    for label,batch in banks(crossed).items():
        for task in batch:
            start = tokens[task.prompt]
            for form,lead in FORMS.items():
                text = lead+task.left
                prefix = tokens[task.prompt+text]
                if prefix[:len(start)]!=start or len(prefix)<=len(start):
                    raise ValueError("changed prompt")
                op = watched[task.target]
                forced = text+" "+task.target
                if tokens[task.prompt+forced]!=prefix+[op]:
                    raise ValueError("operator changed tokenization")
                complete = forced+" "+task.right+(")" if form=="grouped" else "")+"\n"
                ids = tokens[task.prompt+complete]
                if ids[:len(prefix)+1]!=prefix+[op] or prove(task,dict(line=complete.strip(),ended=True))["status"]!="correct":
                    raise ValueError("invalid canonical continuation")
                result.append(dict(bank=label,name=task.name,form=form,prompt=task.prompt,target=task.target,
                                   prompt_tokens=len(start),first=len(prefix),ids=ids))
    return dict(watched=watched,rows=result)


def capture(source,out,model,build,audit,crossed):
    capture_rows(source,out,model,build,audit,lambda:records(build,model,crossed))


def capture_rows(source,out,model,build,audit,prepare):
    head = source/"raised.slie"
    info = read(source,"raised")
    blob = head.read_bytes()
    with model.open("rb") as f:
        digest = hashlib.file_digest(f,"sha256").digest()
    if (info["release"] is not False or blob[24:56]!=digest or blob[-32:].hex()!=info["stats"]["adapter_id"]
            or hashlib.sha256(blob[:-32]).digest()!=blob[-32:]):
        raise ValueError("wrong model or head")
    data = prepare()
    data.update(model=digest.hex(),adapter=blob[-32:].hex())
    if audit:
        if data!=read(out,"protocol"):
            raise ValueError("different inputs")
    else:
        exp.save(out/"protocol.json",data)
    watch = [arg for i in data["watched"].values() for arg in ("--watch",str(i))]
    # Capture features at the operator only. Later decisions use free generation.
    payload = exp.lines([[r["first"],*r["ids"][:r["first"]+1]] for r in data["rows"]])
    result = subprocess.check_output([build/"slie","explain-sequences",model,"--features",*watch,head],
                                     input=payload,text=True,timeout=900)
    path = out/"scores.tsv"
    if audit:
        if result!=path.read_text():
            raise ValueError("different scores")
    else:
        with path.open("x") as f:
            f.write(result)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source",type=Path)
    parser.add_argument("out",type=Path)
    parser.add_argument("--model",type=Path,default=Path("models/qwen.gguf"))
    parser.add_argument("--build",type=Path,default=Path("build"))
    parser.add_argument("--audit",action="store_true")
    parser.add_argument("--crossed",action="store_true")
    capture(**vars(parser.parse_args()))
