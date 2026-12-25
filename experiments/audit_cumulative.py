"""Regrade every output and enforce historical and fresh paired gates independently."""
from dataclasses import asdict
import json

from cumulative_transfer import fit,prior,panel,TARGET,PATHS,r,transfer,check,OUT
from slie_cpp import range_checks,retention,paired_checks

OLD = 1184
TOTAL = 1312


def evaluate(ancestor,grades,extra,groups):
    check(len(ancestor)==OLD and set(grades)==set(extra)=={"full","child"},"arms")
    for k,bank in grades.items():
        check(len(bank)==TOTAL and len(set(extra[k]))==len(extra[k]) and all(
            type(i) is int and 0<=i<TOTAL and bank[i]=="unsupported" for i in extra[k]),"coverage")
    a,b,c = ancestor,grades["full"],grades["child"]
    gains,losses = fit.select(a,b[:OLD],[i for i in extra["full"] if i<OLD])
    check(gains==groups["gains"] and losses==groups["repairs"] and
          [i for i in extra["full"] if i<OLD]==groups["supplement"],"training panel")
    def historical(k):
        return tuple(i for i in extra[k] if i<OLD)
    history = retention.cumulative(*[dict(enumerate(bank[:OLD])) for bank in (a,b,c)],
                                   parent_extra=historical("full"),candidate_extra=historical("child"))
    fresh = {}
    for label,lo in (("same",OLD),("paraphrase",OLD+64)):
        ids = range(lo,lo+64)
        pairs = tuple(zip(ids[::2],ids[1::2],strict=True))
        score = paired_checks.compare_pairs(pairs,*[{i:v[i] for i in ids} for v in (b,c)])
        fresh[label] = asdict(score)
    extra_losses = [i for i in extra["full"] if i>=OLD and c[i]!="pass" and i not in extra["child"]]
    return dict(historical=asdict(history),fresh=fresh,extra_losses=extra_losses,
                repairs=losses,overall=transfer.changes(b,c),old=transfer.changes(b[:OLD],c[:OLD]),
                passed=history.passed and not extra_losses and all(
                    f["gained"]>0 and f["individual_losses"]==0 for f in fresh.values()))


def audit():
    spec = panel()
    plan = r.read(OUT/"plan.json")
    fit.validate(plan)
    for name,path in PATHS.items():
        check(r.read(TARGET/name/"plan.json")==dict(spec,adapter=r.t.digest(path)),"manifest")
    for a,b in zip(spec["tasks"][OLD::2],spec["tasks"][OLD+1::2],strict=True):
        check(a[0]=="head" and b[0]=="drop" and a[1:4]==b[1:4] and
              a[-1].replace("Keep only","Discard").replace("Keep","Remove")==b[-1],"pair")
    old = list(map(json.loads,fit.REPORT.read_text().splitlines()))
    rules,memo = {},{}
    def grade(t,line):
        key = tuple(t[:4])
        if key not in rules:
            rules[key] = transfer.specification(t)[1:]
        if (key,line) not in memo:
            def status(fn):
                x,y = [fn(*t[2:4],line,rule,limit=64) for rule in rules[key]]
                check(x==y,"verifier disagreement")
                return x.status
            primary = status(transfer.verify)
            memo[key,line] = primary, status(range_checks.verify) if primary=="unsupported" else None
        return memo[key,line]
    for fmt,d in zip(spec["formats"],old,strict=True):
        check(fmt==d["format"],"precision")
        sections = [r.read(TARGET/"child"/f"{fmt}-{k}.json") for k in
                    ("transfer","history","confirmation","wording","extract")]
        check(list(map(len,sections))==[192,672,64,128,128],"sections")
        banks = dict(full=prior.load(fmt,"full"),child=sum(sections,[]))
        for name in banks:
            banks[name] += r.read(TARGET/name/f"{fmt}-fresh.json")
        pieces = transfer.vocabulary(r.BUILD/"slie",r.MODEL,
             {x[0] for bank in banks.values() for row in bank for x in row})
        grades,extra,supplement = {},{},{}
        for name,bank in banks.items():
            labels = [grade(t,transfer.line(row,pieces,n)) for row,t,n in
                      zip(bank,spec["tasks"],spec["lengths"],strict=True)]
            grades[name] = [v for v,_ in labels]
            extra[name] = [i for i,(_,s) in enumerate(labels) if s=="pass"]
            supplement[name] = {i:s for i,(_,s) in enumerate(labels) if s}
        check(grades["full"][:OLD]==d["grades"]["full"] and
              [i for i in extra["full"] if i<OLD]==d["extra"]["full"],"control")
        groups = plan["groups"][fmt]
        result = evaluate(d["grades"]["contrast"],grades,extra,groups)
        def changed(i):
            return prior.first_change(banks["full"][i],banks["child"][i])
        result["loss_positions"] = {i:changed(i) for i in result["overall"]["losses"]}
        result["changed_gains"] = {i:changed(i) for i in groups["gains"] if changed(i)}
        yield dict(format=fmt,results=result,grades=grades,extra=extra,supplement=supplement)


if __name__=="__main__":
    for row in audit():
        print(json.dumps(row),flush=True)
