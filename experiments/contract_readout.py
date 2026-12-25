"""Compare natural logits with a held-out linear probe of the same pre-output features."""
import argparse
import csv
import math
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from experiments.contract_branches import paired,summarize
from experiments.contract_probe import exp,read,OPS,FORMS

LABELS = tuple(OPS.values())
RIDGE = 0.0001


def dot(a,b):
    return math.fsum(x*y for x,y in zip(a,b,strict=True))


def gram(features):
    unit = []
    for x in features:
        norm = math.sqrt(dot(x,x))
        if not math.isfinite(norm) or not norm:
            raise ValueError("invalid feature vector")
        unit.append([v/norm for v in x])
    matrix = []
    for i,x in enumerate(unit):
        row = [dot(x,y) for y in unit[:i+1]]
        for j,v in enumerate(row[:-1]):
            matrix[j].append(v)
        matrix.append(row)
    return matrix


def predict(matrix,labels,train,test,classes=LABELS):
    # Dual ridge regression on unit-length features. Only training examples
    # enter the Cholesky factor and the one-hot right-hand sides.
    if set(train)&set(test) or {labels[i] for i in train}!=set(classes):
        raise ValueError("overlap or incomplete labels")
    lower = []
    for a,i in enumerate(train):
        row = []
        for b,j in enumerate(train[:a]):
            row.append((matrix[i][j]-dot(row,lower[b][:b]))/lower[b][b])
        row.append(math.sqrt(matrix[i][i]+RIDGE-dot(row,row)))
        lower.append(row)
    result = {i:{} for i in test}
    for label in classes:
        z = []
        for a,i in enumerate(train):
            z.append(((labels[i]==label)-dot(z,lower[a][:a]))/lower[a][a])
        weights = [0.]*len(train)
        for a in reversed(range(len(train))):
            residual = math.fsum(weights[b]*lower[b][a] for b in range(a+1,len(train)))
            weights[a] = (z[a]-residual)/lower[a][a]
        for i in test:
            result[i][label]=dot(weights,[matrix[i][j] for j in train])
    return result


def load(out,data):
    with (out/"scores.tsv").open() as f:
        rows = list(csv.DictReader(f,delimiter="\t"))
    scores = {"base":[],"child":[]}
    features,predicted = [],[]
    if len(rows)!=2*len(data["rows"]):
        raise ValueError("missing scores")
    for i,record in enumerate(data["rows"]):
        pair = rows[2*i:2*i+2]
        features.append(list(map(float,pair[0]["features"].split(","))))
        if len(features[-1])!=896 or pair[1]["features"]:
            raise ValueError("unexpected hidden size or repeated features")
        predicted.append(int(pair[1]["predicted"]))
        for label,row in zip(scores,pair,strict=True):
            values = {k:float(row["score_"+str(v)]) for k,v in data["watched"].items()}
            if (row["adapter"]!=("base" if label=="base" else data["adapter"])
                    or int(row["row"])!=i or int(row["position"])!=record["first"]
                    or int(row["target"])!=data["watched"][record["target"]]
                    or values[record["target"]]!=float(row["target_after"])
                    or not all(map(math.isfinite,values.values())) or max(values.values())>float(row["predicted_after"])):
                raise ValueError("inconsistent score")
            scores[label].append(values)
    return scores,features,predicted


def metrics(rows,scores,indices):
    correct = []
    for i in indices:
        values = scores[i]
        label = rows[i]["target"]
        correct.append(values[label]>max(v for k,v in values.items() if k!=label))
    triples = {}
    for i,ok in zip(indices,correct,strict=True):
        triples.setdefault(rows[i]["name"].rsplit("_",1)[0],[]).append(ok)
    if any(len(v)!=3 for v in triples.values()):
        raise ValueError("incomplete triple")
    return dict(correct=sum(correct),triples=sum(all(v) for v in triples.values()))


def crossed_report(out,other,audit):
    data = read(out,"protocol")
    paired(data)
    crossed = read(other,"protocol")
    paired(crossed,True)
    if any(data[k]!=crossed[k] for k in ("model","adapter","watched")):
        raise ValueError("checkpoint or operators changed")
    observations = []
    for directory,spec in ((out,data),(other,crossed)):
        scores,features,_ = load(directory,spec)
        observations.extend((r,x,scores["base"][i],scores["child"][i])
                            for i,(r,x) in enumerate(zip(spec["rows"],features,strict=True)))
    result = {}
    for form in FORMS:
        entries = [entry for entry in observations if entry[0]["form"]==form]
        rows,vectors,base,child = zip(*entries)
        labels = [r["target"] for r in rows]
        training = [i for i,r in enumerate(rows) if r["bank"]=="development"]
        tests = [i for i,r in enumerate(rows) if r["bank"]!="development"]
        probe = predict(gram(vectors),labels,training,tests)
        for key in ("names","wording","transfer"):
            subset = [i for i in tests if rows[i]["bank"]==key]
            result[key+"_"+form] = {k:metrics(rows,v,subset)
                                    for k,v in dict(base=base,child=child,probe=probe).items()}
            if key=="transfer" and read(out,"readout")["scores"][key+"_"+form]!=result[key+"_"+form]:
                raise ValueError("adding controls changed transfer score")
    print(result,flush=True)
    if audit:
        if read(other,"crossed")!=result:
            raise ValueError("crossed results changed")
    else:
        exp.save(other/"crossed.json",result)


def run(out,audit,crossed=None):
    if crossed:
        return crossed_report(out,crossed,audit)
    data = read(out,"protocol")
    batch = paired(data)
    rows = data["rows"]
    scores,features,predicted = load(out,data)
    labels = [r["target"] for r in rows]
    report = {}
    for form in FORMS:
        dev,new = [[i for i,r in enumerate(rows) if r["bank"]==key and r["form"]==form]
                   for key in ("development","transfer")]
        matrix = gram([features[i] for i in dev+new])
        local = [labels[i] for i in dev+new]
        train = list(range(len(dev)))
        probe = {}
        for name in sorted({rows[i]["name"].split("__")[0] for i in dev}):
            test = [j for j,i in enumerate(dev) if rows[i]["name"].split("__")[0]==name]
            probe.update(predict(matrix,local,[j for j in train if j not in test],test))
        probe.update(predict(matrix,local,train,list(range(len(dev),len(dev)+len(new)))))
        frozen = {i:probe[j] for j,i in enumerate(dev+new)}
        for key,subset in (("development",dev),("transfer",new)):
            report[key+"_"+form]={k:metrics(rows,v,subset) for k,v in dict(**scores,probe=frozen).items()}
    result = dict(scores=report,ridge=RIDGE,adapter=data["adapter"],release=False)
    print(report,flush=True)
    if audit:
        if read(out,"readout")!=result:
            raise ValueError("readout mismatch")
        for backend in ("cpu","metal"):
            saved = read(out,backend)
            if (saved["adapter"]!=data["adapter"] or saved["release"] is not False or
                    summarize(batch,saved["natural"],saved["forced"])!=saved["summary"]):
                raise ValueError("branch summary mismatch")
            if backend=="cpu" and predicted!=[x["trace"][0][0] for x in saved["natural"]]:
                raise ValueError("operator prediction differs from generation")
    else:
        exp.save(out/"readout.json",result)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out",type=Path)
    parser.add_argument("--audit",action="store_true")
    parser.add_argument("--crossed",type=Path)
    run(**vars(parser.parse_args()))
