"""Frozen-first, equal-budget replay of six adapters and a frozen retry baseline."""
import json
from pathlib import Path
import sys
from time import monotonic

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from experiments import slice_replication as r
from experiments.audit_slice import alternate
from experiments.slice_trial import oracle,Sampler,q,check
from experiments.slice_stream_reference import identity

# Both implementations describe positions only. The model sees two worked cases
# during retries, never a source expression or hidden test result.
FRESH=(
 ("walk","Read the suffix starting at index start backwards, skipping two elements between picks.",
  lambda a,k:a[k:][::-3],lambda n,k:range(n-1,k-1,-3)),
 ("triangle","Extract every third element from index start onwards, then reverse that selection.",
  lambda a,k:a[k::3][::-1],lambda n,k:reversed(range(k,n,3))),
 ("suffix_pair","Return the suffix beginning at start twice in succession.",
  lambda a,k:a[k:]+a[k:],lambda n,k:list(range(k,n))*2),
 ("prefix_last","Append the first start entries in reverse order to the entire list.",
  lambda a,k:a+a[:k][::-1],lambda n,k:list(range(n))+list(range(k-1,-1,-1))),
 ("suffix_first","Put a reversed copy of all entries from position start onwards before the full list.",
  lambda a,k:a[k:][::-1]+a,lambda n,k:list(range(n-1,k-1,-1))+list(range(n))),
 ("fold","Return the reversed first start elements followed by those same elements in forward order.",
  lambda a,k:a[:k][::-1]+a[:k],lambda n,k:list(range(k-1,-1,-1))+list(range(k))),
 ("skip_one","Skip the first start entries and the next one. Reverse the rest.",
  lambda a,k:a[k+1:][::-1],lambda n,k:range(n-1,k,-1)),
 ("reverse_window","Take up to four entries from index start, then return them backwards.",
  lambda a,k:a[k:k+4][::-1],lambda n,k:range(min(n,k+4)-1,k-1,-1)),
 ("evens_after","Return alternate entries starting at start plus one.",
  lambda a,k:a[k+1::2],lambda n,k:range(k+1,n,2)),
 ("omit_one","Remove the entry at index start if present and preserve the order of the others.",
  lambda a,k:a[:k]+a[k+1:],lambda n,k:[i for i in range(n) if i!=k]),
 ("capped","Return the last start entries, keeping at most the first two of those entries.",
  lambda a,k:a[len(a)-k:][:2],lambda n,k:range(n-k,min(n,n-k+2))),
 ("end_stride","Take every second item of the final start entries, beginning at the end and reading backwards.",
  lambda a,k:a[len(a)-k:][::-2],lambda n,k:range(n-1,n-k-1,-2)))
GROUPS={name:r.GROUPS[name] for name in ("renamed","reworded","composed","reserved")}
GROUPS["fresh"]=[(op,"convert","seq","start",desc+" Use list slicing on seq. 0 <= start <= len(seq).")
                 for op,desc,*_ in FRESH]
LISTS=sum(GROUPS.values(),[])
CONTROLS=r.GROUPS["arith"]+r.GROUPS["bits"]
ALL=LISTS+CONTROLS
PAIRS={key:(a,b) for key,_,a,b in (*FRESH,*r.HELD)}
KEYS=["frozen"]+[f"{arm}-{seed}" for arm in r.ARMS for seed in r.SEED_SET]
SEEDS=(None,43)


def mapping(t,n,k,second=False):
    if t in r.TASKS:
        return r.expected(t,n,k,second)
    if t in r.NEW or t in GROUPS["fresh"]:
        first,other=PAIRS[t[0]]
        return tuple(other(n,k) if second else first(list(range(n)),k))
    if t in LISTS:
        return (alternate if second else oracle)(t[0],n,k)
    raise ValueError("unknown task")


def hint(t):
    examples=[f"{t[2]}={list(range(n))}, {t[3]}={k} gives {list(mapping(t,n,k))}."
              for n,k in ((4,0),(5,2))]
    return q.prompt((*t[:-1],t[-1]+" "+" ".join(examples)))


def classify(t,row,second=False):
    return r.slice_checks.verify(t[2],t[3],bytes.fromhex(row["raw"]),
        lambda n,k:mapping(t,n,k,second),limit=64 if second else 32).status


def eligible(base):
    return [t for t in LISTS if classify(t,base[q.prompt(t)])=="wrong"]


def plan(build,model,library,root):
    spec=identity(build,model,library,root)
    train=r.read(root,"plan")["train"]
    check(len(set(map(q.prompt,ALL)))==len(ALL) and all(
        not set(rows).intersection(map(q.prompt,ALL)) for rows in train.values()),"panel overlap")
    return dict(model=spec["model"],cli=spec["cli"],adapters=spec["adapters"],library=spec["library"],
                source=r.digest(root/"plan.json"),driver=r.digest(__file__),trace=r.digest(q.__file__),
                checker=r.digest(r.slice_checks.__file__),groups=GROUPS,controls=CONTROLS,
                seeds=SEEDS,hints=list(map(hint,LISTS)),release=False,
                gate="both seeds strictly improve fresh and previously reserved panels vs frozen retries, no lost passes")


def run(build,model,library,root,out):
    spec=plan(build,model,library,root)
    out.mkdir(mode=0o700,exist_ok=False)
    def save(name,data):
        with (out/(name+".json")).open("x") as f:
            json.dump(data,f,allow_nan=False)
    save("plan",spec)
    with q.Engine(model,slots=2048,backend="metal",concurrency=4,q8=False) as e:
        check(Path(e._lib._name).samefile(library),"library mismatch")
        base=r.replay(e,0,ALL)
        save("base",base)
        tasks=eligible(base[0])
        print("eligible",len(tasks),flush=True)
        for key in KEYS:
            slot=0 if key=="frozen" else e._stage(root/(key+".slie"),spec["adapters"][key],
                                                  q.BASE,final_down=True)
            try:
                start=monotonic()
                pairs=[r.replay(e if seed is None else Sampler(e,seed),slot,tasks,hint) for seed in SEEDS]
                save(key,dict(pairs=pairs,seconds=monotonic()-start))
                print(key,[t[0] for t in tasks if any(classify(t,p[0][q.prompt(t)])=="pass"
                                                       for p in pairs)],flush=True)
            finally:
                if slot:
                    check(e._retire(slot),"retire failed")
        restored=q.trace(e,0,ALL,4)
        r.validate([base[0],restored],ALL)
        save("retired",restored)


if __name__=="__main__":
    run(*map(Path,sys.argv[1:]))
