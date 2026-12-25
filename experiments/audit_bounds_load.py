"""Check raw Metal streams, work, selected edits and simultaneous token gaps."""
from itertools import permutations
import json
from pathlib import Path
from statistics import median
import sys
from bounds_load import SOURCE,MODES,TARGETS,OTHERS,check,r,transfer,slice_bounds


def inspect_row(record,spec):
    rows = record["rows"]
    counts = record["counts"]
    check(len(rows)==len(counts)==3 and counts[0]==len(rows[0]),"coverage")
    check(type(record["ns"]) is int and record["ns"]>=0,"duration")
    work = 0
    gaps = []
    for j,(row,count,index) in enumerate(zip(rows,counts,(record["index"],*OTHERS),strict=True)):
        length = spec["lengths"][index]
        work += length-2048+len(row)-1
        check(0<count<=len(row)<=(20 if j else 16) and all(x[3:5]==[2048,length] for x in row),"cache")
        check(all(x[5]>0 for x in row) and all(a[5]<b[5] for a,b in zip(row,row[1:])),"clock")
        check(all(not x[2] for x in row[:-1]),"premature stop")
        if j:
            check(count<len(row) and (row[-1][2]=="stop" or
                  (row[-1][2]=="length" and len(row)==20)),"neighbor incomplete")
            left,right = row[count-1][5],row[count][5]
            check(left<=rows[0][-1][5] and right>=rows[0][-1][5]+record["ns"],"no overlap")
            gaps.append(right-left)
        else:
            check(all(b"\n" not in bytes.fromhex(x[1]) for x in row[:-1]) and
                  (row[-1][2] or b"\n" in bytes.fromhex(row[-1][1])),"invalid first line")
    check(work==record["work"],"work")
    return [[x[:5] for x in row] for row in rows],max(gaps)/1e6


def audit(out):
    plan = r.read(out/"plan.json")
    spec = r.read(SOURCE)
    check(all(r.t.digest(p)==digest for p,digest in plan["inputs"].items()),"input drift")
    check(plan["orders"]==list(map(list,permutations(MODES))) and plan["formats"]==spec["formats"]
          and plan["others"]==list(OTHERS) and plan["targets"]==list(TARGETS),"schedule")
    rules = {i:transfer.specification(spec["tasks"][i]) for i in TARGETS}
    print("setup median ms",median(plan["setup_ns"])/1e6)
    for fmt in plan["formats"]:
        data = [json.loads(line) for line in (out/f"{fmt}.jsonl").read_text().splitlines()]
        expected = [(i,m) for order in plan["orders"] for i in TARGETS for m in order]
        check([(d["index"],d["mode"]) for d in data]==expected,"missing or reordered trial")
        baseline,edits = {},{}
        stats = {m:[] for m in MODES}
        for record in data:
            rows,gap = inspect_row(record,spec)
            i,m = record["index"],record["mode"]
            check(rows==baseline.setdefault(i,rows),"output drift")
            if i not in edits:
                raw = b"".join(bytes.fromhex(x[1]) for x in rows[0])
                line,sep,_ = raw.partition(b"\n")
                ref,a,b = rules[i]
                edit = slice_bounds.exchange(*spec["tasks"][i][2:4],line+sep,a,b)
                check(edit in (None,ref),"reference mismatch")
                edits[i] = edit.hex() if edit else None
            check(record["edit"]==(None if m=="off" else edits[i]),"wrong edit")
            stats[m].append((record["ns"]/1e6,gap))
        for m,values in stats.items():
            times,gaps = zip(*values)
            print(fmt,m,len(values),median(times),median(gaps),sorted(gaps)[22],max(gaps),
                  [i for i in edits if edits[i] and m!="off"])


if __name__=="__main__":
    audit(Path(sys.argv[1]))
