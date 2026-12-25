"""Post-hoc lexical retrieval and adapter interaction on the frozen formula panel."""
from pathlib import Path
import json
import re
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from experiments.formula_holdout import banks,compare,score,q,tasks,DIGEST,audit_answers
from experiments.formula_fit import encode

STOP = set("a an the of to for from how in at on as with after if and or by one each find return given is are this these two integer integers".split())


def words(desc):
    return set(re.findall("[a-z]+",desc.lower()))-STOP


def nearest(desc,sources):
    query = words(desc)
    def rank(prompt):
        tokens = words(sources[prompt])
        return len(query & tokens)/max(1,len(query | tokens))
    item = max(sorted(sources),key=rank)
    return item if rank(item)>0 else None


def run(build,model,source,fit,out):
    baseline = score(build,model,source,fit,out)
    training = json.loads((fit/"fit.json").read_text())["training"]
    sources = {q.prompt(t):t[-1] for _,_,_,t,_ in tasks() if q.prompt(t) in training}
    if len(sources)!=7:
        raise ValueError("missing example")
    groups = banks()
    prompts = sum(groups.values(),[])
    chosen = {q.prompt(t):nearest(t[-1],sources) for t in prompts}
    def render(t):
        p = q.prompt(t)
        example = chosen[p]
        return example+training[example]+"\n"+p if example else p
    ids = encode(build/"slie",model,list(dict.fromkeys(list(chosen)+list(map(render,prompts)))))
    directory = out/"retrieval"
    directory.mkdir(mode=0o700,exist_ok=False)
    (directory/"inputs.json").write_text(json.dumps({q.prompt(t):render(t) for t in prompts},indent=2))
    records = {}
    for width in (4,1):
        with q.Engine(model,slots=512,concurrency=4,backend="metal",q8=False) as engine:
            slot = engine._stage(fit/"candidate.slie",DIGEST,q.BASE,final_down=True)
            for name in (("base","fit") if width==4 else ("fit","base")):
                rows = q.trace(engine,slot if name=="fit" else 0,
                               prompts if width==4 else prompts[::-1],width,render=render)
                records[name,width] = rows
                (directory/f"{name}-{width}.json").write_text(json.dumps(rows))
            if not engine._retire(slot):
                raise ValueError("retire failed")
    checked = audit_answers(build/"slie",model,list(records.values()))
    original = {name:json.loads((out/f"{name}-4.json").read_text()) for name in ("base","fit")}
    for name in original:
        for p in chosen:
            for field in ("raw","generated"):
                value = records[name,4][p][field]
                if (records[name,1][p][field]!=value or
                        not chosen[p] and value!=original[name][p][field]):
                    raise ValueError("replay or no-example drift")
    summary = dict(reference=baseline["scores"],checked=checked,release=False)
    for name,group in groups.items():
        summary[name] = dict(retrieved=sum(bool(chosen[q.prompt(t)]) for t in group),
            before=sum(len(ids[q.prompt(t)]) for t in group),
            after=sum(len(ids[render(t)]) for t in group),
            retrieval=compare(group,original["base"],records["base",4]),
            combined=compare(group,original["base"],records["fit",4]),
            vs_retrieval=compare(group,records["base",4],records["fit",4]))
    (directory/"results.json").write_text(json.dumps(summary,indent=2))


if __name__=="__main__":
    run(*map(Path,sys.argv[1:]))
