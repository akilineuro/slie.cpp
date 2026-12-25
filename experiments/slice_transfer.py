"""Test whether one learned reversal transfers to new compositions of list operations."""
from pathlib import Path
import json
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from experiments.slice_retries import audit,validate,check,replay,Sampler,q,ARMS,SEEDS,digest,read,audit_answers
from slie_cpp.slice_checks import verify

# Two independent specifications, one by slicing, the other by enumerating indices.
CASES=(
 ("even_back","Keep the elements at indices less than span that are even, then reverse them.",
  lambda a,k:a[:k:2][::-1],lambda n,k:reversed(range(0,k,2))),
 ("odd_back","Keep the elements at indices less than span that are odd, then reverse them.",
  lambda a,k:a[1:k:2][::-1],lambda n,k:reversed(range(1,k,2))),
 ("hop_back","Start at index span, keep every second element from there, then reverse the result.",
  lambda a,k:a[k::2][::-1],lambda n,k:reversed(range(k,n,2))),
 ("back_hop","Remove the first span elements. Read what remains from the end taking every second element.",
  lambda a,k:a[k:][::-2],lambda n,k:range(n-1,k-1,-2)),
 ("trim","Remove span elements from each end, keeping the middle or an empty list if the cuts overlap.",
  lambda a,k:a[k:len(a)-k],lambda n,k:range(k,n-k)),
 ("trim_back","Remove span elements from each end, then reverse the middle. Return an empty list for overlapping cuts.",
  lambda a,k:a[k:len(a)-k][::-1],lambda n,k:range(n-k-1,k-1,-1)),
 ("repeat","Return the first span elements twice in succession.",
  lambda a,k:a[:k]+a[:k],lambda n,k:list(range(k))*2),
 ("mirror","Return the first span elements followed by those same elements in reverse order.",
  lambda a,k:a[:k]+a[:k][::-1],lambda n,k:list(range(k))+list(range(k-1,-1,-1))),
 ("tail_mirror","Discard the first span elements. Return the remaining elements followed by a reversed copy of them.",
  lambda a,k:a[k:]+a[k:][::-1],lambda n,k:list(range(k,n))+list(range(n-1,k-1,-1))),
 ("swap_reverse","Move the first span elements to the end in reverse order. Leave all other elements in their original order.",
  lambda a,k:a[k:]+a[:k][::-1],lambda n,k:list(range(k,n))+list(range(k-1,-1,-1))),
 ("reverse_swap","Split before index span. Return the reversed second part followed by the first part in original order.",
  lambda a,k:a[k:][::-1]+a[:k],lambda n,k:list(range(n-1,k-1,-1))+list(range(k))),
 ("both","Split before index span. Reverse each part separately and join them in the original part order.",
  lambda a,k:a[:k][::-1]+a[k:][::-1],lambda n,k:list(range(k-1,-1,-1))+list(range(n-1,k-1,-1))))
TASKS=[(op,"arrange","data","span",desc+" Use list slicing on data. 0 <= span <= len(data).")
       for op,desc,*_ in CASES]
RULES={op:(a,b) for op,_,a,b in CASES}


def expected(t,n,k,alternate=False):
    a,b=RULES[t[0]]
    return tuple(b(n,k) if alternate else a(list(range(n)),k))


def hint(t):
    examples=[f"data={list(range(n))}, span={k} gives {list(expected(t,n,k))}." for n,k in ((4,0),(5,2))]
    return q.prompt((*t[:-1],t[-1]+" "+" ".join(examples)))


def score(t,bank,alternate=False):
    raw=bytes.fromhex(bank[q.prompt(t)]["raw"])
    return verify("data","span",raw,lambda n,k:expected(t,n,k,alternate),limit=64 if alternate else 32).status


def plan(source):
    return dict(driver=digest(__file__),source=digest(source/"plan.json"),
                adapter=digest(source/"candidate.slie"),tasks=TASKS,hints=list(map(hint,TASKS)),
                seeds=SEEDS,arms=ARMS,gate="strict superset of frozen retry successes",release=False)


def analyze(source,out):
    check(read(out,"plan")==json.loads(json.dumps(plan(source))),"changed plan")
    records=read(out,"direct")
    validate(records,TASKS)
    base=records[0]
    wrong=[t for t in TASKS if score(t,base)=="wrong"]
    direct={t[0] for t in TASKS if score(t,base,True)=="pass"}
    print("direct",sorted(direct),"eligible",len(wrong))
    results=[]
    for arm in ARMS:
        solved=direct.copy()
        for i in range(len(SEEDS)):
            pair=read(out,f"{arm}-{i}")
            records.extend(pair)
            validate(pair,wrong)
            for t in wrong:
                if t[0] not in solved and score(t,pair[0])=="pass":
                    check(score(t,pair[0],True)=="pass","larger domain failed")
                    solved.add(t[0])
        print(arm,"gains",sorted(solved-direct))
        results.append(solved)
    restored=read(out,"retired")
    validate([base,restored],TASKS)
    print("transfer gate",results[0]<results[1])
    return [*records,restored]


def main(mode,build,model,library,source,out):
    audit(build,model,library,source)
    for t in TASKS:
        for n in range(65):
            for k in range(n+1):
                check(expected(t,n,k)==expected(t,n,k,True),"bad reference")
    if mode=="run":
        out.mkdir(mode=0o700,exist_ok=False)
        def save(key,data):
            (out/(key+".json")).write_text(json.dumps(data,allow_nan=False))
        with q.Engine(model,slots=2048,backend="metal",concurrency=4,q8=False) as engine:
            check(Path(engine._lib._name).samefile(library),"library mismatch")
            save("plan",plan(source))
            direct=replay(engine,0,TASKS)
            save("direct",direct)
            wrong=[t for t in TASKS if score(t,direct[0])=="wrong"]
            slot=engine._stage(source/"candidate.slie",read(source,"fit")["info"]["adapter_id"],
                               q.BASE,final_down=True)
            try:
                for arm,index in zip(ARMS,(0,slot)):
                    for i,seed in enumerate(SEEDS):
                        worker=engine if seed is None else Sampler(engine,seed)
                        save(f"{arm}-{i}",replay(worker,index,wrong,hint))
            finally:
                check(engine._retire(slot),"retirement failed")
            save("retired",q.trace(engine,0,TASKS,4))
    elif mode!="audit":
        raise ValueError("expected run or audit")
    print("transfer traces",audit_answers(build/"slie",model,analyze(source,out)))


if __name__=="__main__":
    main(sys.argv[1],*map(Path,sys.argv[2:]))
