"""Recompute the retry tree from isolated outputs and independent grid checks."""
import sys
from transfer_retry import ROOT, ARMS, SEEDS, POLICIES, r, check, frozen, save
from slie_cpp.formula_checks import grid_verdict
from arithmetic_predict import verify


def grid(task,raw):
    op,k,a,b = task[:4]
    def expected(x,y):
        if op==0:
            return (y+x)*k
        if op==1:
            return (x-y)*k
        if op==2:
            return y+k*x
        if op==3:
            return x-k*y
        raise ValueError("unknown operation")
    cases = [(x,y,expected(x,y)) for x in range(-8,7,3) for y in range(-7,8,3)]
    return grid_verdict(a,b,cases,raw)


def summarize(status):
    correct = [i for i,x in enumerate(status) if x=="pass"]
    pairs = [i//2 for i in range(0,len(status),2) if status[i:i+2]==["pass","pass"]]
    return dict(correct=correct,pairs=pairs,unknown=status.count("unknown"))


def verify_rows(data,order,traces,status):
    n = len(status["parent"])
    check(n>0 and n%2==0 and all(len(status[k])==len(traces[k])==n for k in ("parent",*order)),"size")
    before,after = data["before"],data["after"]
    check(len(data["rows"])==n and all(not sample["active"] and not sample["queued"] and
          sample["reserved"]==sample["resident"]==2048 for sample in (before,after)),"drain")
    cost,extras,final = 0,[],[]
    for expected,(i,attempts,accepted,line) in enumerate(data["rows"]):
        check(type(i) is int and i==expected,"coverage")
        path = ["parent"]
        for name in order:
            if status[path[-1]][i]!="fail":
                break
            path.append(name)
        check(len(path)==len(attempts),"policy")
        for j,(name,attempt) in enumerate(zip(path,attempts,strict=True)):
            trace = traces[name][i]
            prompt = trace[0][4]
            check(attempt==[[v[0] for v in trace],"".join(v[1] for v in trace),prompt,2048],"trace")
            work = prompt-2048
            if j==1 and name in SEEDS and not traces["parent"][i][-1][2]:
                work = (work-1)%64+1
            cost += work+len(trace)-1
        selected = len(path)>1 and status[path[-1]][i]=="pass"
        check(accepted is selected,"selection")
        chosen = path[-1] if selected else "parent"
        raw = bytes.fromhex("".join(v[1] for v in traces[chosen][i]))
        first,sep,_ = raw.partition(b"\n")
        check(line==(first+sep).hex(),"emitted bytes")
        extras.append(len(path)-1)
        final.append(status[chosen][i])
    check(cost==after["processed"]-before["processed"],"position count")
    return dict(**summarize(final),extra=sum(extras),second=extras.count(2),processed=cost)


def audit(run):
    spec = frozen()
    inputs = {str(p):r.t.digest(p) for p in [ROOT/"plan.json",*[ROOT/(s+".json") for s in ARMS]]}
    traces,status,raw,policies = {},{},{},{}
    for name in ARMS:
        src = r.read(ROOT/(name+".json"))
        check(src["plan"]==inputs[str(ROOT/"plan.json")],"plan binding")
        panel = spec["reword" if name=="reword" else "main"]
        traces[name] = src["bank"]
        lines,marks = verify(panel,traces[name])
        status[name] = []
        for i,(line,mark) in enumerate(zip(lines,marks,strict=True)):
            task = spec["main"]["tasks"][i]
            check(task[:4]==panel["tasks"][i][:4],"paired specification")
            decision = grid(task,bytes.fromhex(line))
            check(decision=={"wrong":"fail","unsupported":"unknown","pass":"pass"}[mark],"verifier disagreement")
            status[name].append(decision)
        raw[name] = summarize(status[name])
        raw[name]["processed"] = sum(size-2048+len(row)-1 for size,row in zip(panel["lengths"],traces[name],strict=True))
    capacity = r.read(ROOT/"capacity.json")
    files = ["python/slie_cpp/adapter_slots.py",ROOT/"plan.json"]
    check(capacity=={str(p):r.t.digest(p) for p in [str((ROOT.parent.parent/"experiments/transfer_slots.py").resolve()),*files]},"capacity")
    parent = set(raw["parent"]["correct"])
    for policy,order in POLICIES.items():
        path = ROOT/("retry-"+policy+".json")
        data = r.read(path)
        check(data["inputs"]==inputs,"input identity")
        result = verify_rows(data,order,traces,status)
        check(parent<=set(result["correct"]),"parent regression")
        result["repairs"] = sorted(set(result["correct"])-parent)
        policies[policy] = result
        result["digest"] = r.t.digest(path)
        print(policy,len(result["correct"]),len(result["pairs"]),result["extra"],result["processed"],flush=True)
    baseline = policies["reword"]
    shared = set.intersection(*(set(policies["both"+s]["pairs"]) for s in SEEDS))-set(baseline["pairs"])
    preserved = all(set(baseline["correct"])<=set(policies["both"+s]["correct"]) for s in SEEDS)
    report = dict(inputs=inputs,capacity=capacity,isolated=raw,policies=policies,shared=sorted(shared),passed=bool(shared and preserved))
    print("shared additional pairs",sorted(shared))
    path = ROOT/"report.json"
    if run:
        save(path,report)
    check(r.read(path)==report,"audit")


if __name__=="__main__":
    check(sys.argv[1:] in (["run"],["audit"]),"mode")
    audit(sys.argv[1]=="run")
