"""Exploratory check of the ordinary replay branch on remaining mirrored pairs."""
from itertools import combinations
from experiments.growth_scope import measure
from experiments.paired_skills import ROOT, panel, read
from slie_cpp.evaluation.engine import sha


def cases(groups):
    seen = {"".join(sorted(y)) for k, rows in groups.items() if k != "retention" for _,y in rows}
    return [(name, x, f"Symbol exercise\n{name}({x}) = ", x[::stride])
            for a,b in combinations("123456789", 2) if a+b not in seen
            for x in (a+b,b+a) for name,stride in (("miv",-1),("tor",1))]


def run():
    path = ROOT/"baseline.gguf"
    digest = read("baseline")["model"]
    if sha(path) != digest or sha(ROOT/"design.json") != read("baseline")["design"]:
        raise ValueError("changed input")
    prompts = cases(read("design")["panels"])
    result = dict(model=digest, prompts=prompts)
    for mode in ("plain","cached","header"):
        streams = measure(path, prompts, mode)
        if mode == "header":
            if streams != result["cached"]["streams"]:
                raise ValueError("cache mismatch")
            continue
        hits = {}
        for (name,x,_,target),stream in zip(prompts,streams,strict=True):
            line, sep, _ = b"".join(bytes.fromhex(s[1]) for s in stream).partition(b"\n")
            if not sep and stream[-1][-1] != "stop":
                line = b""
            hits.setdefault(x,{})[name] = [line == target.encode(), line == ''.join(sorted(x,reverse=True)).encode()]
        summary = dict(pairs=len(hits)//2,
            reverse=sum(h["miv"][0] for h in hits.values()),
            descending=sum(h["miv"][1] for h in hits.values()),
            copy=sum(h["tor"][0] for h in hits.values()),
            joint=sum(h["miv"][0] and h["tor"][0] for h in hits.values()),
            both_orders=sum(all(all(v[0] for v in hits[y].values()) for y in (x,x[::-1]))
                            for x in hits if x < x[::-1]))
        result[mode] = dict(summary=summary, streams=streams)
        print(mode, summary, flush=True)
    if sha(path) != digest:
        raise ValueError("changed checkpoint")
    panel.save(ROOT/"order.json",result)


if __name__ == "__main__":
    run()
