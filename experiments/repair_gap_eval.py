"""Cross-check selected supervision and direct answers after the second correction."""
import json
import math
import sys

from repair_gap import ROOT,PARENT,build,validate,first,fit,r,check,transfer
from count_replay_eval import CLI,generate,panel,DEST,grade,score_rows,screen


def reconstruct(lines,prompts,answers,masks):
    """Decode supervision back to teacher positions without using the run partitioner."""
    check(len(prompts)==len(answers)==len(masks)==16 and len(set(map(tuple,prompts)))==16,"panel")
    decisions = {}
    for line in lines:
        tag,*fields = line.split()
        n,start,*ids = map(int,fields)
        train = tag==b"span-at"
        check((train or tag==b"keep-at-int4") and 0<n<=start,"row")
        i = prompts.index(ids[:n])
        a = answers[i]
        begin = start-n
        end = len(ids)-n+int(not train)
        check(begin<end<=len(a) and ids[n:]==a[:len(ids)-n],"teacher input")
        for j in range(begin,end):
            check((i,j) not in decisions and masks[i][j]!=train,"position overlap or role")
            rival = answers[i^1][2] if j==2 else (25 if j==3 and i%2 else 15)
            if rival==a[j]:
                rival = 0
            decisions[i,j] = (i,j,train,[n,*prompts[i],*a[:j+1],rival])
    check(len(decisions)==112 and sum(x[2] for x in decisions.values())==9,"coverage")
    return [decisions[k] for k in sorted(decisions)]


def metrics(rows,scores,info):
    report = {}
    for name,table in scores.items():
        bad = [k for k,rec in table.items() if rec[0]!=1]
        selected = [k for k,row in enumerate(rows) if row[2]]
        if name=="parent":
            check(sorted(bad)==selected,"unexpected parent errors")
        losses = [table[k][1] for k in selected]
        expected = float(info["initial_nll" if name=="parent" else "training_nll"])
        error = abs(math.fsum(losses)/len(losses)-expected)
        check(error<.001,"inference loss differs")
        report[name] = dict(error=error,remaining=[k for k in bad if k in selected],
                            lost=[k for k in bad if k not in selected])
        for j,label in ((2,"count"),(3,"separator"),(4,"stride")):
            indices = [k for k,(i,pos,_,_) in enumerate(rows) if i%2 and pos==j]
            report[name][label] = dict(correct=sum(table[k][0]==1 for k in indices),
                                        mean_gap=math.fsum(table[k][2] for k in indices)/len(indices))
    return report


def evaluate(run):
    plan,body = build()
    info = validate(plan)
    full = panel()
    check(r.read(DEST/"parent/plan.json")==dict(full,adapter=r.t.digest(first.PARENT)),"original panel")
    ids = sum(full["pairs"],[])+list(range(1312,1440))
    tasks = [full["tasks"][i] for i in ids]
    spec = dict(full,tasks=tasks,lengths=[full["lengths"][i] for i in ids])
    before = r.read(first.ROOT/"answers.json")
    check(before["manifest"]["panel"]==spec,"prior panel")
    prompts = fit.encode([spec["prefix"]+t[-1] for t in tasks[:16]])
    refs = [transfer.specification(t)[0].decode() for t in tasks[:16]]
    answers = fit.encode([v if i%2 else v.replace("[:","[0:",1) for i,v in enumerate(refs)])
    rows = reconstruct(body.splitlines()[19:],prompts,answers,plan["masks"])
    paths = dict(parent=PARENT,child=ROOT/"child.slie")
    sources = [__file__,CLI,*paths.values(),first.ROOT/"answers.json",fit.BASE/"int4.json",
               DEST/"parent/int4-fresh.json",first.ROOT/"report.json"]
    manifest = dict(panel=spec,inputs={str(p):r.t.digest(p) for p in sources})
    dest = ROOT/"answers.json"
    if run:
        check(not dest.exists(),"existing answers")
        bank = generate(paths["child"],spec)
        with dest.open("x") as f:
            json.dump(dict(manifest=manifest,bank=bank),f)
    saved = r.read(dest)
    check(saved["manifest"]==manifest,"inputs")
    original = r.read(fit.BASE/"int4.json")
    banks = dict(parent=before["bank"],child=saved["bank"],
                 original=[original[i] for i in ids[:16]]+r.read(DEST/"parent/int4-fresh.json"))
    scores = score_rows(ROOT/"scores.tsv",rows,paths,banks,run)
    report = metrics(rows,scores,info)
    grades,extras,lines = grade(spec,banks)
    def compare(source,target):
        return screen(grades[source],grades[target],extras[source],extras[target])
    prior = r.read(first.ROOT/"report.json")["results"]["child"]
    check(all(prior[k]==v for k,v in compare("original","parent").items()),"prior grades")
    comparisons = {k:compare(k,"child") for k in ("original","parent")}
    protected = [i for i,m in enumerate(plan["masks"]) if all(m)]
    changed = [i for i in protected if lines["parent"][i]!=lines["child"][i]]
    return dict(scores=report,comparison=comparisons,changed_protected_lines=changed,
                development=grades["child"][16:].count("pass"),
                passed=not changed and not report["child"]["lost"] and all(v["passed"] for v in comparisons.values()))


if __name__=="__main__":
    check(sys.argv[1:] in (["run"],["audit"]),"mode")
    result = evaluate(sys.argv[1]=="run")
    dest = ROOT/"report.json"
    if sys.argv[1]=="run":
        with dest.open("x") as f:
            json.dump(result,f)
    check(r.read(dest)==result,"report mismatch")
    print(json.dumps(result))
