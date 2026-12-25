"""Matched linear probes of intermediate Qwen residuals, with no live model changes."""
import argparse
from array import array
import csv
import hashlib
import math
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from experiments.layer_trace import DEPTHS,POSITIONS,positions,exp,read
from experiments.wording_readout import ARMS,CLASSES,TEST,ridge,validate

DEPTH_KEYS = (*DEPTHS,"norm")


def load_trace(path,rows,expected):
    views = {depth:{key:[] for key in POSITIONS} for depth in DEPTH_KEYS}
    with path.open() as f:
        reader=csv.reader(f,delimiter="\t")
        if next(reader,None)!=["row","position","depth","values"]:
            raise ValueError("wrong trace header")
        for i,(r,reference) in enumerate(zip(rows,expected,strict=True)):
            offsets=positions(r)
            for depth in DEPTH_KEYS:
                for j in range(offsets["instruction"],r["first"]):
                    row=next(reader,None)
                    if not row or len(row)!=4 or row[:3]!=[str(i),str(j),depth]:
                        raise ValueError(f"wrong trace coordinate {i} {j} {depth}")
                    values=array("f",map(float,row[3].split(",")))
                    if len(values)!=len(reference) or not all(map(math.isfinite,values)):
                        raise ValueError("invalid residual")
                    for key,pos in offsets.items():
                        if j==pos:
                            views[depth][key].append(values)
            if views["norm"]["operand"][-1]!=array("f",reference):
                raise ValueError(f"final feature mismatch at {i}")
        if next(reader,None) is not None:
            raise ValueError("extra trace rows")
    return views


def kernel(vectors):
    if not hasattr(math,"sumprod"):
        return ridge.gram(vectors)
    # math.sumprod is accelerated for homogeneous lists of floats on Python 3.12.
    unit=[]
    for x in vectors:
        norm=math.sqrt(ridge.dot(x,x))
        if not norm or not math.isfinite(norm):
            raise ValueError("invalid norm")
        unit.append([v/norm for v in x])
    matrix=[]
    for i,x in enumerate(unit):
        row=[math.sumprod(x,y) for y in unit[:i+1]]
        for j,v in enumerate(row[:-1]):
            matrix[j].append(v)
        matrix.append(row)
    return matrix


def classify(rows,sets,features):
    labels=[r["target"] for r in rows]
    matrix=kernel(features)
    tests=sum((sets[k] for k in (*TEST,"control")),[])
    result={}
    for arm in ARMS:
        scores=ridge.predict(matrix,labels,sets[arm]+sets["replay"],tests,classes=CLASSES)
        result[arm]={k:ridge.metrics(rows,scores,sets[k]) for k in (*TEST,"control")}
    return result


def analyze(source,out):
    data=read(source,"protocol")
    sets=validate(data)
    _,features,_=ridge.load(source,data)
    views=load_trace(out/"trace.tsv",data["rows"],features)
    baseline=read(source,"readout")["scores"]
    result={}
    for depth,states in views.items():
        result[depth]={}
        for key,x in states.items():
            scores=classify(data["rows"],sets,x)
            result[depth][key]=scores
            if depth=="norm" and key=="operand":
                for arm in ARMS:
                    if any(baseline[k][arm]!=v for k,v in scores[arm].items()):
                        raise ValueError("final probe mismatch")
            print(depth,key,[(sum(scores[arm][k]["correct"] for k in TEST),
                  sum(scores[arm][k]["triples"] for k in TEST),
                  scores[arm]["control"]["correct"]) for arm in ARMS],flush=True)
    with (out/"trace.tsv").open("rb") as f:
        digest=hashlib.file_digest(f,"sha256").hexdigest()
    return dict(model=data["model"],trace=digest,scores=result,ridge=ridge.RIDGE,release=False)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source",type=Path)
    parser.add_argument("out",type=Path)
    parser.add_argument("--audit",action="store_true")
    a=parser.parse_args()
    report=analyze(a.source,a.out)
    if a.audit:
        if read(a.out,"results")!=report:
            raise ValueError("different readout")
    else:
        exp.save(a.out/"results.json",report)
