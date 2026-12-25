"""Post-hoc answer budget and verifier coverage diagnostic for the locked holdout."""
from collections import Counter
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from experiments import slice_strength_holdout as h
from experiments.formula_fit import encode

REFERENCE = {
    "trim":"stream[depth:len(stream)-depth]",
    "front":"stream[:depth]+stream",
    "bookends":"stream[:depth]+stream[len(stream)-depth:]",
    "thirds":"stream[len(stream)-depth::3]",
    "before":"stream[:len(stream)-depth:2]",
    "backwards":"stream[:len(stream)-depth][::-1]",
    "suffix_first":"stream[depth:][::-1]+stream",
    "trailing_window":"stream[:len(stream)-depth][:5]",
    "odd_inner":"stream[depth+1:len(stream)-depth:2]",
    "reverse_triples":"stream[:len(stream)-depth][::-3]",
    "trailing_stride":"stream[len(stream)-depth::5]",
    "strided_head":"stream[:depth:4]",
    "clipped_reverse":"stream[depth:depth+2][::-1]",
    "every_fifth":"stream[depth+2::5]",
    "skip_block":"stream[:depth]+stream[depth+3:]",
    "join_head":"stream[:depth]+stream[::-1]",
    "append_end":"stream[::-1]+stream[len(stream)-depth:]",
    "take_prefix":"stream[:len(stream)-depth]+stream[:len(stream)-depth]",
    "skip_count":"stream[depth:-1:2]",
}


def run(build,model,out):
    tasks=h.PANELS["reworded"]+h.PANELS["novel"]
    h.check(set(REFERENCE)=={t[0] for t in tasks},"missing reference")
    prompt=h.q.prompt
    answers={prompt(t):" "+REFERENCE[t[0]]+"\n" for t in tasks}
    bank={p:dict(raw=a.encode().hex()) for p,a in answers.items()}
    h.check(h.wins(tasks,bank)==set(REFERENCE),"bad reference")
    ids=encode(build/"slie",model,[*answers,*(p+a for p,a in answers.items())])
    sizes={}
    for t in tasks:
        p=prompt(t)
        full=ids[p+answers[p]]
        h.check(full[:len(ids[p])]==ids[p],"prompt boundary changed")
        sizes[t[0]]=len(full)-len(ids[p])
    print("reference token counts",sizes)
    for name in ["base",*(f"{v}-{seed}" for v in (300,1000) for seed in h.SEEDS)]:
        bank=h.r.read(out,name)[0]
        counts=Counter()
        for t in tasks:
            row=bank[prompt(t)]
            raw=bytes.fromhex(row["raw"])
            if b"\n" not in raw:
                counts["no newline"]+=1
                continue
            verdict=h.r.slice_checks.verify(t[2],t[3],raw,lambda n,k:h.expected(t,n,k,True),limit=64)
            counts[verdict.status]+=1
            if verdict.witness and verdict.witness[1]==0:
                counts["first failure at zero depth"]+=1
                apply=h.r.slice_checks.parse(t[2],t[3],raw)
                try:
                    if all(apply(n,k)==h.expected(t,n,k,True) for n in range(1,65) for k in range(1,n+1)):
                        counts["only zero depth"]+=1
                        print(name,"only zero depth",t[0])
                except (ZeroDivisionError,ValueError):
                    pass  # A positive depth raised, so the error is not confined to zero.
        print(name,dict(counts),"maximum tokens",max(len(bank[prompt(t)]["generated"]) for t in tasks))


if __name__=="__main__":
    run(*map(Path,sys.argv[1:]))
