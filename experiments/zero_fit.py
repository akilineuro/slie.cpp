"""Matched INT4 final FFN fits for explicit-zero repairs and opposite instructions."""
from hashlib import sha256
from pathlib import Path
import json
import subprocess
import sys
from time import monotonic

import audit_gap_transfer as previous
from cumulative_fit import encode,prior,r,transfer,check

OUT = Path("runs/zero-fit-01")
BASE = previous.DEST
PARENT = previous.FOLDER/"200.slie"
TOOL = Path("build-targets/slie-fit-down")
ARMS = ("first","span")
HEAD = (528,536,544,552,612,620,624,628)
FLAGS = ["--share-prefix","--batch-suffixes","--no-loss-stop","--metal-replay",
         "--extended-replay","--reuse-replay","--metal-targets","int4"]
HEADER = (b"final-down-v1/log2/seed101\nno-loss-stop-v1\nshared-prefix-v1\nbatch-suffixes-v1\n"
          b"metal-tagged-replay-v1\nextended-replay-v1\nreuse-replay-v1\nmetal-targets-v1/int4\n")


def fresh():
    for changed in (False,True):
        for left,right in (("readings","quota"),("packets","portion"),("signals","extent"),("entries","budget")):
            for k in range(2,10):
                for mode in ("head","drop"):
                    action = (("Retain","Discard") if changed else ("Keep","Remove"))[mode=="drop"]
                    instruction = (f"From the result, take every {k}th item starting at index 0."
                                   if changed else f"Select indices 0, {k}, {2*k}, {3*k}, ... from the result.")
                    instruction = instruction.replace("2th","2nd").replace("3th","3rd")
                    prompt = (f"def pick_interval({left}, {right}):\n"
                              f"    # {action} the first {right} items of {left}. {instruction}\n"
                              f"    # Use Python slicing with 0 <= {right} <= len({left}).\n    return")
                    yield [mode,k,left,right,prompt]


def opposite(tasks,i):
    mode,k,left,right,text = tasks[i]
    other = text.replace("Keep the first","Remove the first").replace("Take the first","Skip the first")
    check(mode=="head" and text!=other,"unknown instruction")
    matches = [j for j,t in enumerate(tasks) if t==["drop",k,left,right,other]]
    check(len(matches)==1,"ambiguous opposite")
    return matches[0]


def train_row(arm,prompt,good,bad,head):
    check(arm in ARMS and prompt and good and bad,"training")
    j = 2 if head else 3
    check(good[:j]==bad[:j] and len(bad)>j and good[j]==(15 if head else 486)
          and bad[j]!=good[j],"divergence")
    stop = len(good) if head and arm=="span" else j+1
    return ["span-at",len(prompt),len(prompt)+j,*prompt,*good[:stop]]


def build():
    spec,parent = previous.setup()
    check(parent==PARENT and r.read(BASE/"plan.json")==spec,"source")
    report = list(map(json.loads,(BASE/"report.jsonl").read_text().splitlines()))
    check([d["format"] for d in report]==spec["formats"],"coverage")
    pairs = [[i,opposite(spec["tasks"],i)] for i in HEAD]
    ids = sum(pairs,[])
    tests = list(fresh())
    check(len(tests)==128 and len({t[-1] for t in spec["tasks"]+tests})==1440,"fresh")
    prompts = encode([spec["prefix"]+spec["tasks"][i][-1] for i in ids])
    teacher = prior.load("int4","contrast")
    banks = {f:r.read(BASE/f"{f}.json") for f in spec["formats"]}
    rules = {i:transfer.specification(spec["tasks"][i]) for i in ids}
    gold = encode([rules[i][0].decode() for i in ids])
    for n,i in enumerate(ids):
        if i in HEAD:
            gold[n] = [t[0] for t in teacher[i]]
    pieces = transfer.vocabulary(r.BUILD/"slie",r.MODEL,{x[0] for bank in banks.values()
             for i in ids for x in bank[i]}|set(sum(gold,[])))
    guards,protected,counts = [],{},{}
    for d in report:
        fmt = d["format"]
        protected[fmt] = []
        counts[fmt] = 0
        for i,prompt in zip(ids,prompts,strict=True):
            task = spec["tasks"][i]
            row = banks[fmt][i]
            check(len(prompt)==spec["lengths"][i],"prompt")
            line = transfer.line(row,pieces,len(prompt))
            a,b = [transfer.verify(*task[2:4],line,rule,limit=64) for rule in rules[i][1:]]
            check(a==b and a.status==d["grades"]["child"][i],"grade")
            if fmt=="int4":
                check(a.status=="wrong" or (a.status=="unsupported" and
                      ((i==552 and len(row)==32 and not line.endswith(b"\n")) or
                       (i==556 and b"," in line and line.startswith(b" rows[qty:0:qty,")))),"failure")
            elif a.status=="pass":
                protected[fmt].append(i)
                guards.append(["keep-"+fmt,len(prompt),*prompt,*[x[0] for x in row[:-1]]])
                counts[fmt] += len(row)
    check(list(map(len,protected.values()))==[10,9,0],"controls")
    for i,good in zip(ids,gold,strict=True):
        line = b"".join(pieces[x][1] for x in good)
        check(all(transfer.verify(*spec["tasks"][i][2:4],line,fn,limit=64).status=="pass"
                  for fn in rules[i][1:]),"unverified target")
    bodies = {}
    for arm in ARMS:
        rows = [train_row(arm,p,good,[x[0] for x in banks["int4"][i]],i in HEAD)
                for i,p,good in zip(ids,prompts,gold,strict=True)]
        check(sum(len(row)-3-row[2] for row in rows)==(16 if arm=="first" else 56),"targets")
        bodies[arm] = "".join(" ".join(map(str,row))+"\n" for row in guards+rows).encode()
    paths = [__file__,PARENT,TOOL,r.MODEL,BASE/"report.jsonl",BASE/"plan.json",
             *(BASE/f"{fmt}.json" for fmt in banks)]
    return dict(inputs={str(p):r.t.digest(p) for p in paths},pairs=pairs,protected=protected,counts=counts,
                flags=FLAGS,recipes={k:sha256(HEADER+v).hexdigest() for k,v in bodies.items()},tests=tests,
                criterion="repair all training pairs in INT4, no lost passes including supplemental, new complete pairs in both fresh groups per precision"),bodies


def validate(plan,arm):
    info = r.read(OUT/f"{arm}.json")["info"]
    data = (OUT/f"{arm}.slie").read_bytes()
    check(all(r.t.digest(p)==v for p,v in plan["inputs"].items()),"inputs")
    check(data[:8]==b"SLIEFFN1" and data[24:56].hex()==plan["inputs"][str(r.MODEL)] and
          data[56:88].hex()==info["recipe_id"]==plan["recipes"][arm] and
          data[88:120]==PARENT.read_bytes()[-32:] and data[88:120].hex()==info["parent_id"] and
          data[-32:]==sha256(data[:-32]).digest() and data[-32:].hex()==info["adapter_id"],"lineage")
    check(info["rank"]=="20" and info["target_kv"]=="int4" and
          int(info["targets"])==(16 if arm=="first" else 56) and
          int(info["protected_rows"])==2*sum(plan["counts"].values()) and
          0<float(info["training_nll"])<float(info["initial_nll"])<float("inf") and
          0<=float(info["max_drift"])<1e-4,"fit")


if __name__=="__main__":
    plan,bodies = build()
    source = OUT/"plan.json"
    if not source.exists():
        source.write_text(json.dumps(plan))
    check(plan==r.read(source),"frozen plan")
    for arm in sys.argv[1:]:
        check(arm in ARMS,"arm")
        output = OUT/f"{arm}.slie"
        if not output.exists():
            start = monotonic()
            result = subprocess.check_output([TOOL,r.MODEL,output,"--seed","101",*FLAGS,"--parent",PARENT],
                                             input=bodies[arm],timeout=600)
            info = dict(row.split("\t") for row in result.decode().splitlines())
            print(arm,info,flush=True)
            (OUT/f"{arm}.json").write_text(json.dumps(dict(seconds=monotonic()-start,info=info)))
        validate(plan,arm)
