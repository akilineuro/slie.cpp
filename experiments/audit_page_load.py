"""Verify each trace and compare all requests with the first resubmission."""
from pathlib import Path
from statistics import median
import sys

from page_load import check, r, MODES, orders, metrics, plan
from experiments.token_traces import vocabulary


def trace(row,pieces):
    for token,raw,finish,_,_,stamp in row:
        stop,piece = pieces[token]
        check(type(stamp) is int and stamp>0,"timestamp")
        check((finish=="stop")==stop and raw==("" if stop else piece.hex()),"piece")
    return [event[:3] for event in row]


def audit(out,spec):
    recorded = r.read(out/"plan.json")
    # Accept a saved runner with a different command-line entry point only
    # when its measured code is byte-identical and its digest is pinned.
    runner = Path(__file__).with_name("page_load.py")
    snapshot = out/"runner.py"
    if snapshot.exists():
        def body(path):
            return path.read_bytes().split(b'\nif __name__==',1)[0]
        check(body(snapshot)==body(runner),"measurement drift")
        spec = dict(spec,inputs={**spec["inputs"],str(runner):r.t.digest(snapshot)})
    check(spec==recorded,"plan drift")
    data = {}
    tokens = set()
    for i,size in enumerate(spec["sizes"]):
        for j,order in enumerate(orders()):
            batch = r.read(out/f"{i}-{j}.json")
            check(tuple(x["mode"] for x in batch)==order,"order")
            for x in batch:
                check(x["size"]==size and type(x["start"]) is int and x["start"]>0,"input")
                for row in [x["first"],*x["rows"]]:
                    tokens.update(event[0] for event in row)
            data[i,j] = batch
    pieces = vocabulary(r.BUILD/"slie",r.MODEL,tokens)
    for i,size in enumerate(spec["sizes"]):
        results = {m:[] for m in MODES}
        changes = {m:[0,0,0] for m in MODES}
        baseline = None
        for j,_ in enumerate(orders()):
            for x in sorted(data[i,j],key=lambda x:x["mode"]):
                mode = x["mode"]
                results[mode].append(metrics(x,spec["lengths"]))
                initial = [trace(x["first"],pieces),x["counts"]]
                final = [trace(row,pieces) for row in x["rows"]]
                initial.extend(row[:n] for row,n in zip(final,x["counts"]))
                if baseline is None:
                    baseline = initial,final
                check(initial==baseline[0],"pre-switch drift")
                for k,(a,b) in enumerate(zip(baseline[1],final,strict=True)):
                    changes[mode][k] += int(a!=b)
        for mode,rows in results.items():
            print(size,mode,"medians",*[round(median(col),2) for col in zip(*rows)],
                  "max gap",round(max(row[2] for row in rows),2),"changed",changes[mode])


if __name__=="__main__":
    audit(Path(sys.argv[1]),plan()[0])
