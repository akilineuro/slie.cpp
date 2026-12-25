"""Paired generation outcomes for two refits of the same parent."""
from collections import Counter

from experiments.range_continuation_eval import exposure,answer
from experiments.range_decisions import fork,WATCH,DIGITS
from experiments.range_retention import read,results


def compare(sibling,child,prior_losses,required,guards,disputed):
    if sibling.keys()!=child.keys() or not prior_losses<=required<=child.keys():
        raise ValueError("incomplete paired history")
    old={c for c,row in sibling.items() if row["ok"]}
    new={c for c,row in child.items() if row["ok"]}
    if old-required or prior_losses&old:
        raise ValueError("inconsistent retention set")
    counts=Counter()
    changes=[]
    for c in sorted(old^new):
        diff=fork(sibling[c]["trace"],child[c]["trace"])
        if not diff:
            raise ValueError("correctness changed without divergence")
        if diff["old"] in DIGITS and diff["new"]==60:
            diff["decision"]="closed_inside_number"
        elif diff["old"]==60 and diff["new"] in DIGITS:
            diff["decision"]="continued_number"
        effect="gain" if c in new else "loss"
        counts[effect+"/"+diff["decision"]]+=1
        changes.append(dict(case=c,effect=effect,**diff))
    recovery=Counter()
    for c in sorted(prior_losses):
        text=sibling[c]["text"]
        k=len(text)-1
        if k<0 or exposure(c,k,sibling[c])!=60 or text[k]!="]":
            raise ValueError("expected premature list close")
        kind="protected" if (c,k) in guards else "disputed" if (c,k) in disputed else None
        if not kind:
            raise ValueError("missing replay coverage")
        token=exposure(c,k,child[c])
        status=("complete" if c in new else "earlier" if token is None else
                "later" if token==11 else "same")
        recovery[kind+"/"+status]+=1
    return dict(sibling=len(old),candidate=len(new),both=len(old&new),gained=len(new-old),
                lost=len(old-new),recovery=dict(recovery),changes=changes,counts=dict(counts))


def first_error(case,row):
    if row["ok"]:
        return None
    expected=answer(case)
    return next((k for k,(x,y) in enumerate(zip(expected,row["text"])) if x!=y),
                min(len(expected),len(row["text"])))


def loss_positions(parent,child,lost):
    """An already incorrect parent can still lose a correct intermediate step."""
    counts=Counter()
    for c in lost:
        before,after=first_error(c,parent[c]),first_error(c,child[c])
        if after is None:
            raise ValueError("loss marked correct")
        status=("parent_correct" if before is None else "earlier" if after<before else
                "later" if after>before else "same")
        counts[status]+=1
    return dict(counts)


def drift(parent,child,points):
    """Compare watched punctuation scores only on identical correct prefixes."""
    deltas=[]
    changed=0
    for c,k in sorted(points):
        old=exposure(c,k,parent[c])
        new=exposure(c,k,child[c])
        if old is None or new is None:
            continue
        changed+=old!=new
        before,after=parent[c]["trace"][k][1],child[c]["trace"][k][1]
        deltas.append(max(abs(before[WATCH.index(t)]-after[WATCH.index(t)]) for t in (11,60)))
    return dict(total=len(points),matched=len(deltas),changed=changed,
                over_tolerance=sum(d>1e-5 for d in deltas),max_drift=max(deltas,default=None))


def audit(a,spec,b):
    from experiments.range_endpoint_eval import parent_record
    sibling,child,parent={},{},{}
    for i,(cases,_) in enumerate(spec["history"]):
        name="child" if i==len(spec["history"])-1 else f"history{i}"
        for dest,path in ((parent,parent_record(a,spec,b,i)),(sibling,a.eighth/f"{b}-{name}.json"),(child,a.dest/f"{b}-history{i}.json")):
            rows=read(path)
            results(rows,cases)
            dest.update(zip(cases,rows,strict=True))
    guards=set(spec["guards"])
    original={(tuple(c),k) for c,k in read(a.eighth/"protocol.json")["guards"]}
    if not original<guards:
        raise ValueError("original guards missing or no additions")
    report=compare(sibling,child,set(spec["prior_losses"][b]),set(spec["required"][b]),
                   guards,set(spec["disagreements"]))
    report["loss_vs_parent"]=loss_positions(parent,child,
        [d["case"] for d in report["changes"] if d["effect"]=="loss"])
    report["digits"]=digit_risk(parent,sibling,child)
    report["original"]=drift(parent,child,original)
    report["added"]=drift(parent,child,guards-original)
    return report


def digit_risk(parent,sibling,child):
    """Find new bracket wins inside numbers with a correct digit in both controls."""
    compared=0
    cuts=[]
    for c in sorted(child):
        expected=answer(c)
        for k,char in enumerate(expected):
            if not char.isdigit() or k==0 or not expected[k-1].isdigit():
                continue
            token=DIGITS[int(char)]
            if exposure(c,k,parent[c])!=token or exposure(c,k,sibling[c])!=token:
                continue
            choice=exposure(c,k,child[c])
            if choice is None:
                continue
            compared+=1
            if choice!=60:
                continue
            def margin(rows):
                scores=rows[c]["trace"][k][1]
                return scores[WATCH.index(token)]-scores[WATCH.index(60)]
            leads=[margin(rows) for rows in (parent,sibling,child)]
            if min(leads[:2])<0 or leads[2]>0:
                raise ValueError("digit and close scores disagree with selections")
            cuts.append(dict(case=c,position=k,digit=int(char),parent=leads[0],
                             sibling=leads[1],child=leads[2]))
    return dict(compared=compared,cuts=cuts)
