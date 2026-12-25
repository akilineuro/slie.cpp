"""Confirmation with 12 paraphrases and 12 new tasks under the same bounded retry plan."""
from pathlib import Path
import json
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from experiments.slice_live_plan import POLICIES,retries,flatten
from experiments.slice_retry_matrix import q,r,check,mapping,ALL,GROUPS,plan
from experiments.slice_transfer import TASKS

REWORD=(
 "Read indices 0, 2, 4 and so on below pivot, in descending order.",
 "Return all odd-indexed entries before pivot in descending index order.",
 "Reverse the selection at indices pivot, pivot+2, pivot+4, and so on.",
 "From the end step backwards by two, stopping before any index below pivot.",
 "Discard pivot entries at either end. Return nothing if those regions meet or overlap.",
 "Read the interior backwards after removing pivot entries on each side, or return an empty list if no interior remains.",
 "Join two copies of the leading pivot elements.",
 "Take the leading pivot elements and then append a backwards copy of them.",
 "Take the elements at or beyond pivot, then append a backwards copy of those elements.",
 "Take all entries starting at pivot, then append the entries before pivot backwards.",
 "Read from the final record down through index pivot, then append all records before pivot in forward order.",
 "Read the first pivot entries backwards, followed by the rest backwards.")
UNSEEN=(
 ("remove_pair","Discard the first pivot entries and the final two entries, allowing overlap.",
  lambda a,k:a[k:-2],lambda n,k:range(k,n-2)),
 ("reverse_pair","Read backwards after discarding the first pivot entries and the final two, allowing overlap.",
  lambda a,k:a[k:-2][::-1],lambda n,k:range(n-3,k-1,-1)),
 ("skip_three","Read every fourth entry starting at pivot.",
  lambda a,k:a[k::4],lambda n,k:range(k,n,4)),
 ("every_fourth","Return every fourth element from the end of the list through index pivot inclusive.",
  lambda a,k:a[k:][::-4],lambda n,k:range(n-1,k-1,-4)),
 ("duplicate_end","Append another copy of everything starting at index pivot.",
  lambda a,k:a+a[k:],lambda n,k:list(range(n))+list(range(k,n))),
 ("prepend_end","Prepend a copy of the last pivot entries to all entries.",
  lambda a,k:a[len(a)-k:]+a,lambda n,k:list(range(n-k,n))+list(range(n))),
 ("repeat_end","Return the last pivot entries twice in sequence.",
  lambda a,k:a[len(a)-k:]*2,lambda n,k:list(range(n-k,n))*2),
 ("inside_out","Read backwards through the entries strictly before pivot, followed by the entire original list.",
  lambda a,k:a[:k][::-1]+a,lambda n,k:list(range(k-1,-1,-1))+list(range(n))),
 ("reverse_rest","Return all entries then append a backwards copy of the entries at and beyond pivot.",
  lambda a,k:a+a[k:][::-1],lambda n,k:list(range(n))+list(range(n-1,k-1,-1))),
 ("middle_pair","Read only the second and third entries of the first pivot entries, when present.",
  lambda a,k:a[:k][1:3],lambda n,k:range(1,min(k,3))),
 ("halve_tail","Keep entries at even indices below pivot, then append all entries from pivot.",
  lambda a,k:a[:k:2]+a[k:],lambda n,k:list(range(0,k,2))+list(range(k,n))),
 ("skip_inside","Keep the first pivot entries and append every second entry starting at pivot.",
  lambda a,k:a[:k]+a[k::2],lambda n,k:list(range(k))+list(range(k,n,2))))
CASES=[(t[0],desc) for t,desc in zip(TASKS,REWORD,strict=True)]+[row[:2] for row in UNSEEN]
TEST=[(op,"rebuild","records","pivot",desc+" Use list slicing on records. 0 <= pivot <= len(records).")
      for op,desc in CASES]


def rule(i,n,k,second):
    if i<len(TASKS):
        return mapping(TASKS[i],n,k,second)
    _,_,a,b=UNSEEN[i-len(TASKS)]
    return tuple(b(n,k) if second else a(list(range(n)),k))


def verify(i,line):
    def status(second):
        return r.slice_checks.verify("records","pivot",line,lambda n,k:rule(i,n,k,second),
                                     limit=64 if second else 32).status
    first=status(False)
    if first=="wrong":
        return "fail"
    if first=="pass" and status(True)=="pass":
        return "pass"
    return "unknown"


def render(i):
    t=TEST[i]
    examples=[f"records={list(range(n))}, pivot={k} gives {list(rule(i,n,k,False))}."
              for n,k in ((4,0),(5,2))]
    return q.prompt((*t[:-1],t[-1]+" "+" ".join(examples)))


def assess(data):
    rows=data["rows"]
    check(len(rows)==len(TEST) and {v["index"] for v in rows}==set(range(len(TEST))),"missing cases")
    solved=set()
    for row in rows:
        i=row["index"]
        attempts=row["attempts"]
        verdicts=[verify(i,bytes.fromhex(a["raw"])) for a in attempts]
        retry=verdicts[0]=="fail"
        goal=1 if not retry else (2 if verdicts[1:2]==["pass"] else 3)
        check(len(attempts)==goal,"unexpected retries")
        accepted=retry and verdicts[-1]=="pass"
        chosen=attempts[-1] if accepted else attempts[0]
        line,sep,_=bytes.fromhex(chosen["raw"]).partition(b"\n")
        check(accepted is row["accepted"] and row["line"]==(line+sep).hex(),"wrong answer selection")
        if accepted or verdicts[0]=="pass":
            solved.add(i)
    return solved


def run(mode,build,model,library,root,out):
    check(mode in ("run","audit"),"invalid mode")
    spec=plan(build,model,library,root)
    check(not set(map(q.prompt,TEST)).intersection(map(q.prompt,ALL+r.GROUPS["fit"])),"reused prompt")
    for i in range(len(TEST)):
        for n in range(65):
            for k in range(n+1):
                check(rule(i,n,k,False)==rule(i,n,k,True),"rule mismatch")
    design=dict(spec=spec,helper=r.digest(retries.__file__),driver=r.digest(__file__),policies=POLICIES,
                tasks=TEST,hints=list(map(render,range(len(TEST)))),
                gate="both mixed seeds gain a new operation without any regression vs frozen retries")
    def save(name,value):
        with (out/(name+".json")).open("x") as f:
            json.dump(value,f)
    if mode=="run":
        out.mkdir(mode=0o700,exist_ok=False)
        save("plan",design)
    check(r.read(out,"plan")==json.loads(json.dumps(design)),"changed plan")
    reference={}
    passed=True
    banks=[]
    for name,policy in POLICIES.items():
        if mode=="run":
            with q.Engine(model,slots=2048,backend="metal",concurrency=4,q8=False) as e:
                check(Path(e._lib._name).samefile(library),"library mismatch")
                slots={"frozen":0}
                try:
                    for key,_ in policy:
                        if key not in slots:
                            slots[key]=e._stage(root/(key+".slie"),spec["adapters"][key],q.BASE,final_down=True)
                    def choices(i):
                        return retries.RetryPlan(tuple(retries.Retry(slots[key],render(i),.75 if sample else 0,43)
                                                       for key,sample in policy))
                    for width in (4,1):
                        rows=[flatten(row) for row in retries.first_lines(e,map(q.prompt,TEST),
                              width=width,verify=verify,alternative=choices)]
                        check(not any(e.stats()[k] for k in ("queued","active","reserved")),"not drained")
                        save(f"{name}-{width}",dict(rows=sorted(rows,key=lambda row:row["index"])))
                finally:
                    for slot in slots.values():
                        if slot:
                            check(e._retire(slot),"retire failed")
        data=r.read(out,name+"-4")
        check(data==r.read(out,name+"-1"),"unstable replay")
        solved=assess(data)
        for row in data["rows"]:
            i=row["index"]
            same=row["attempts"][:2]
            check(same==reference.setdefault(i,same),"different frozen calls")
            banks.extend([dict(enumerate(row["attempts"]))]*2)
        print(name,"solved",[TEST[i][0] for i in sorted(solved)],"accepted",
              [TEST[v["index"]][0] for v in data["rows"] if v["accepted"]],flush=True)
        if name=="frozen":
            frozen=solved
        else:
            passed &= frozen<=solved and any(i>=len(TASKS) for i in solved-frozen)
    print("attempts",r.audit_answers(build/"slie",model,banks),"gate",passed)


if __name__=="__main__":
    run(sys.argv[1],*map(Path,sys.argv[2:]))
