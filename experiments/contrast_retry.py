"""Serve three versions with two bounded alternatives after a verified failure."""
from pathlib import Path
import json
import os
import sys

from contrast_transfer import ROOT,check,fit,r,transfer,pair_ids,paired_checks
from page_retry import retries,stage
from slie_cpp import adapter_slots

SOURCE = Path("runs/contrast-transfer-01")
PREFIX = 2048


def run(out):
    spec = r.read(SOURCE/"plan.json")
    paths = dict(parent=fit.base.PARENT,contrast=ROOT/"contrast.slie",compact=fit.COMPACT/"compact.slie")
    for path in paths.values():
        check(r.t.digest(path)==spec["inputs"][str(path)],"version drift")
    check(r.t.digest(r.MODEL)==r.read(ROOT/"plan.json")["inputs"][str(r.MODEL)],"model drift")
    tasks = spec["tasks"][400:]
    prompts = [spec["prefix"]+t[-1] for t in tasks]
    validators = [transfer.specification(t)[1:] for t in tasks]

    def grade(i,line):
        a,b = [transfer.verify(*tasks[i][2:4],line,fn,limit=64) for fn in validators[i]]
        check(a==b,"verifier disagreement")
        return a.status

    def verify(i,line):
        return {"wrong":"fail","pass":"pass","unsupported":"unknown"}[grade(i,line)]

    files = [__file__,adapter_slots.__file__,SOURCE/"plan.json",r.MODEL,*paths.values(),os.environ["SLIE_LIBRARY"],
             retries.__file__,transfer.__file__,paired_checks.__file__]
    out.mkdir(mode=0o700,exist_ok=False)
    (out/"plan.json").write_text(json.dumps({str(f):r.t.digest(f) for f in files}))
    for fmt in spec["formats"]:
        with r.c.Engine(r.MODEL,backend="metal",slots=3072,concurrency=8,
                        public_prefix=spec["prefix"],kv_format=fmt) as e:
            check(Path(e._lib._name).samefile(os.environ["SLIE_LIBRARY"]),"library")
            adapter_slots.set_adapter_slots(e,3)
            slots = {name:stage(e,path) for name,path in paths.items()}
            def alternative(i):
                return retries.RetryPlan(tuple(retries.Retry(slots[k],prompts[i]) for k in ("contrast","compact")))
            rows = []
            before = e.stats()
            for result in retries.first_lines(e,prompts,width=8,refill=8,initial_version=slots["parent"],
                    max_tokens=32,verify=verify,alternative=alternative,reuse_prompt=True,replay_final_page=True):
                i = result.index
                attempts = result.attempts
                n = spec["lengths"][400+i]
                check(PREFIX<n<=PREFIX+64 and all(x.prompt_tokens==n and x.cached_tokens==PREFIX
                      and 1<=len(x.tokens)<=32 for x in attempts),"cache")
                lines = []
                for x in attempts:
                    line,sep,_ = x.raw.partition(b"\n")
                    lines.append(line+sep)
                states = [grade(i,line) for line in lines]
                check(len(states)==(1 if states[0]!="wrong" else
                      2 if len(states)>1 and states[1]=="pass" else 3),"retry count")
                accepted = len(states)>1 and states[-1]=="pass"
                check(result.accepted==accepted and result.line==lines[-1 if accepted else 0],"selection")
                rows.append(dict(index=i,states=states,tokens=[a.tokens for a in attempts]))
            after = e.stats()
            rows.sort(key=lambda x:x["index"])
            check([x["index"] for x in rows]==list(range(128)) and not after["active"] and
                  not after["queued"] and after["reserved"]==after["resident"]==PREFIX,"drain")
            work = after["processed"]-before["processed"]
            expected = sum(spec["lengths"][400+x["index"]]-PREFIX+len(ids)-1 for x in rows for ids in x["tokens"])
            check(work==expected,"work")
            data = dict(rows=rows,processed=work)
            (out/f"{fmt}.json").write_text(json.dumps(data))
            for slot in slots.values():
                check(e._retire(slot),"retire")
            print(fmt,work,flush=True)


def audit(out):
    for path,digest in r.read(out/"plan.json").items():
        check(r.t.digest(path)==digest,"retry input drift")
    spec = r.read(SOURCE/"plan.json")
    tasks = spec["tasks"][400:]
    pairs = tuple(pair for i in range(0,128,16) for pair in pair_ids(tasks,i))
    rules = [transfer.specification(t)[1:] for t in tasks]
    for fmt in spec["formats"]:
        data = r.read(out/f"{fmt}.json")
        banks = [r.read(SOURCE/f"{fmt}-{k}.json")[-128:] for k in ("parent","contrast","compact")]
        pieces = transfer.vocabulary(r.BUILD/"slie",r.MODEL,
            {t for x in data["rows"] for ids in x["tokens"] for t in ids})
        work = 0
        changed = [0]*3
        check([x["index"] for x in data["rows"]]==list(range(128)),"order")
        grades = [{},{},{}]
        for i,row in enumerate(data["rows"]):
            states = row["states"]
            check(len(states)==len(row["tokens"]) and 1<=len(states)<=3,"attempts")
            for j,ids in enumerate(row["tokens"]):
                check(1<=len(ids)<=32,"length")
                work += spec["lengths"][400+i]-PREFIX+len(ids)-1
                raw = bytearray()
                for n,token in enumerate(ids,1):
                    stop,piece = pieces[token]
                    if not stop:
                        raw.extend(piece)
                    check((stop or n==32 or b"\n" in raw)==(n==len(ids)),"line end")
                line,sep,_ = bytes(raw).partition(b"\n")
                a,b = [transfer.verify(*tasks[i][2:4],line+sep,fn,limit=64) for fn in rules[i]]
                check(a==b and a.status==states[j],"grade")
                changed[j] += int(ids!=[event[0] for event in banks[j][i]])
            check(len(states)==(1 if states[0]!="wrong" else
                  2 if len(states)>1 and states[1]=="pass" else 3),"decision")
            for j,bank in enumerate(grades):
                bank[i] = "pass" if "pass" in states[:j+1] else states[0]
        check(work==data["processed"],"positions")
        print(fmt,"positions",data["processed"],"changed",changed)
        for j,bank in enumerate(grades):
            print(j,sum(len(row["states"])>j for row in data["rows"]),list(bank.values()).count("pass"),
                  paired_checks.compare_pairs(pairs,grades[0],bank))


if __name__=="__main__":
    check(sys.argv[1] in ("run","audit"),"mode")
    (run if sys.argv[1]=="run" else audit)(Path(sys.argv[2]))
