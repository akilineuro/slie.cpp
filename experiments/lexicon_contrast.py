"""Read-only paired likelihood decomposition on the frozen independent inputs."""
from experiments.lexicon_panel import ROOT, BUILD, MODEL, QWEN, HEADER, read, save, sha, tokenize
from slie_cpp.guard_audit import scores


def decompose(first, second):
    """Rows are instructions. Columns are alternative line log probabilities."""
    a,b = first
    c,d = second
    left, right = a-b,c-d
    return dict(left=left,right=right,preference=(left+right)/2,
                sensitivity=(left-right)/2,both=left>0 and right<0)


def contrasts(groups):
    for skill in ("A","B"):
        for kind in ("novel","wording"):
            key = skill+"_"+kind
            rows = groups[key]
            for i in (0,1):
                (p,a),(q,b) = rows[i],rows[i+2]
                if p==q or a==b:
                    raise ValueError("invalid pair")
                yield key,i,[(p,a),(p,b),(q,a),(q,b)]


def run():
    design = read("design")
    pin = sha(ROOT/"design.json")
    results = dict(design=pin)
    for header,mode in (("","plain"),(HEADER,"recomputed")):
        cases = list(contrasts(design["panels"]))
        texts = [header+p+s for _,_,rows in cases for p,a in rows for s in ("",a+"\n\n")]
        ids = tokenize(texts)
        seq = []
        for x,y in zip(ids[::2],ids[1::2],strict=True):
            if y[:len(x)]!=x or len(x)==len(y):
                raise ValueError("token boundary")
            seq.append((x,y[len(x):]))
        results[mode] = {}
        for name in ("original","A","ordinary","protected"):
            path = MODEL if name=="original" else ROOT/(name+".gguf")
            digest = sha(path)
            if digest!=read(name)["model"] or read(name)["design"]!=pin:
                raise ValueError("changed source")
            records = scores(path,seq,BUILD)
            if sha(path)!=digest:
                raise ValueError("changed checkpoint")
            rows = []
            for j,(key,i,_) in enumerate(cases):
                group = records[4*j:4*j+4]
                first = [-r[0][2] for r in group]
                line = [-sum(v for _,_,v in r) for r in group]
                rows.append(dict(group=key,index=i,first=decompose(first[:2],first[2:]),
                                 line=decompose(line[:2],line[2:]),values=line))
            results[mode][name] = dict(model=digest,rows=rows)
            print(mode,name,[sum(r[k]["both"] for r in rows) for k in ("first","line")],flush=True)
    if sha(MODEL)!=QWEN:
        raise ValueError("original changed")
    save("likelihood",results)


if __name__=="__main__":
    run()
