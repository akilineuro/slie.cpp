"""Strict per-target scoring for offline synthetic comparisons."""
import math
import subprocess


def parse(text,starts,sequences):
    lines = iter(text.splitlines())
    if next(lines,None)!="row\tposition\ttarget\tpredicted\tnll":
        raise ValueError("missing detail header")
    results = []
    for i,(first,tokens) in enumerate(zip(starts,sequences,strict=True)):
        if not 0<first<len(tokens):
            raise ValueError("invalid boundary")
        result = []
        for position in range(first,len(tokens)):
            fields = next(lines,"").split("\t")
            if len(fields)!=5 or tuple(map(int,fields[:3]))!=(i,position,tokens[position]):
                raise ValueError("unaligned token score")
            prediction,loss = int(fields[3]),float(fields[4])
            if not 0<=prediction<2**32 or not 0<=loss<math.inf:
                raise ValueError("invalid prediction or loss")
            result.append((prediction,loss))
        results.append(result)
    if next(lines,None) is not None:
        raise ValueError("extra token scores")
    return results


def split(text,names,starts,sequences):
    lines = iter(text.splitlines())
    if next(lines,None)!="row\tadapter\tposition\ttarget\tpredicted\tnll" or len(names)!=len(set(names)):
        raise ValueError("unexpected comparison header or names")
    grouped = {name:["row\tposition\ttarget\tpredicted\tnll"] for name in names}
    for line in lines:
        row,version,rest = line.split("\t",2)
        if version not in grouped:
            raise ValueError("unknown adapter")
        grouped[version].append(row+"\t"+rest)
    return {name:parse("\n".join(body),starts,sequences) for name,body in grouped.items()}


def compare(cli,model,tasks,ids,before,versions):
    from experiments.down_qualification import prompt,canonical
    names = ["base"]+[c.digest for c,_ in versions]
    starts,sequences,payload = [],[],[]
    for t in tasks:
        p = prompt(t)
        prefix,seq = ids[p],ids[p+canonical(t)]
        if not prefix or seq[:len(prefix)]!=prefix or len(prefix)>=len(seq):
            raise ValueError("unaligned score prefix")
        starts.append(len(prefix))
        sequences.append(seq)
        payload.append(" ".join(map(str,(len(prefix),*seq)))+"\n")
    output = subprocess.check_output([cli,"compare-down",model,*[c.path for c,_ in versions]],
                                     text=True,input="".join(payload),timeout=300)
    scores = split(output,names,starts,sequences)
    for name,records in zip(names,[before]+[r for _,r in versions],strict=True):
        for t,detail in zip(tasks,scores[name],strict=True):
            records[prompt(t)].update(tokens=len(detail),nll=math.fsum(x[1] for x in detail)/len(detail),
                                       predictions=[x[0] for x in detail],losses=[x[1] for x in detail])
