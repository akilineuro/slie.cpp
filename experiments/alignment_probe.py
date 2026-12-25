"""Read-only synthetic precision screening. No fitting or independent test answers."""
from pathlib import Path
from random import Random
import sys
from experiments.ancestor_trial import tokenize
from experiments.routing_compare import BUILD, MODEL, ORIGINAL, canonical, scores, sha


def samples():
    rng = Random(4381)
    alphabet = "abcdefghijkmnpqrstuvwxyz"
    for _ in range(32):
        for n in range(2,10):
            word = "".join(rng.choices(alphabet,k=n))
            # The answer is the byte length of a generated ASCII literal.
            if len(word.encode("ascii")) != n:
                raise ValueError("length mismatch")
            yield f"print(len(b'{word}'))\n# Output: ", str(n)


def collect(root):
    if sha(MODEL) != ORIGINAL:
        raise ValueError("source changed")
    cases = list(dict.fromkeys(samples()))
    if len(set(cases)) != len(cases):
        raise ValueError("duplicate")
    with (root/"source.json").open("xb") as f:
        f.write(canonical(dict(model=ORIGINAL, cases=cases, rule="first correct Q8 disagreement confirmed on both schedules")))
    ids = tokenize([s for p,t in cases for s in (p,p+t)])
    items = []
    for a,b in zip(ids[::2],ids[1::2],strict=True):
        if b[:-1]!=a:
            raise ValueError("boundary")
        items.append((a,b[-1:]))
    records = []
    for start in range(0,len(items),32):
        batch = items[start:start+32]
        base = scores(MODEL,batch,BUILD)
        good = [i for i,r in enumerate(base) if r[0][0]==r[0][1]]
        if good:
            other = scores(MODEL,[batch[i] for i in good],BUILD,q8=False)
            for i,r in zip(good,other,strict=True):
                if r[0][0]==r[0][1]:
                    continue
                prefix, target = batch[i]
                if any(scores(MODEL,[(prefix,target)],BUILD,serial=True,q8=q)[0][0][:2]!=expected[0][:2]
                       for q,expected in ((True,base[i]),(False,r))):
                    continue
                records.append(dict(index=start+i, x=prefix,target=target[0],rival=r[0][1]))
        print(start+len(batch),len(good),len(records),flush=True)
        if records:
            break
    if sha(MODEL)!=ORIGINAL:
        raise ValueError("source changed")
    with (root/"screen.json").open("xb") as f:
        f.write(canonical(dict(source=sha(root/"source.json"),conflicts=records)))


if __name__=="__main__":
    collect(Path(sys.argv[1]))
