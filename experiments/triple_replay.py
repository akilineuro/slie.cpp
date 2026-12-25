"""Test keeping both original subtraction corrections and their alternate instruction."""
import argparse
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from experiments import wording_pair as pair, wording_decision as decision

prev,fit,crossed=pair.prev,pair.fit,pair.crossed


def panels():
    groups={}
    alternate=("Write an expression that {}.",("adds the two arguments","multiplies the two arguments",
                                               "subtracts argument two from argument one"))
    for i,noun in enumerate("nectarine peach lemon papaya coconut mango apricot plum".split()):
        for j,operands in enumerate((prev.PAIRS[i%4],(("silver_mask","bronze_mask"),("sun_bits","moon_bits"))[i%2])):
            for k,rules in zip((("same","wording"),("operands","both"))[j],(prev.ORIGINAL,alternate)):
                groups.setdefault(k,[]).extend(crossed.make("amount_"+noun,*operands,k,rules,prev.ARITH))
            k=("bits","changed_bits")[j]
            groups.setdefault(k,[]).extend(crossed.make("derive_"+noun,*operands,k,crossed.CHANGED["flags"]))
    return groups


def combine(control,diverse):
    if (len(control)!=31 or len(diverse)!=31 or control[0]!=diverse[0] or control[2:]!=diverse[2:]
            or control[1]==diverse[1] or control[1][1+control[1][0]:]!=diverse[1][1+diverse[1][0]:]):
        raise ValueError("unmatched two-repair inputs")
    return [*control[:2],diverse[1],*control[2:]]


def design(a):
    source=argparse.Namespace(**{**vars(a),"dest":a.pair,"action":"verify"})
    spec,diverse,control,hist,held,prior=pair.design(source)
    digest=prev.train_checked(source,spec,diverse)
    heads=dict(base=fit.exp.BASE,varied=spec["varied"],control=spec["control"],diverse=digest)
    earlier=decision.judge(source,heads,hist,held,prior,spec)
    if earlier!=fit.read(a.pair,"results"):
        raise ValueError("previous decision changed")
    history={**{"history_"+k:v for k,v in hist.items()},**held,"variants":pair.probes()}
    fresh=panels()
    pair.validate_split(history,fresh)
    protocol=dict(model=spec["model"],**heads,protected=29,release=False,
                  repairs=[spec["repairs"][0],"total_agate__probe_2",spec["repairs"][1]],
                  policy="Preserve the historical union and all fresh prior successes. Recover all repairs. Improve subtraction and arithmetic triples over both paired heads in each fresh cell on both devices.",
                  tests={k:[vars(t) for t in tasks] for k,tasks in fresh.items()})
    return protocol,combine(control,diverse),history,fresh,earlier,heads


def collect(a,b,heads,history,fresh):
    results={}
    roots=dict(control=a.matched,diverse=a.pair,triple=a.dest)
    for arm,h in heads.items():
        groups=dict(fresh)
        if arm=="triple":
            groups.update({"past_"+k:v for k,v in history.items()})
        args=argparse.Namespace(**{**vars(a),"dest":roots.get(arm,a.dest)})
        results[arm]=prev.collect(args,b,"multi" if arm in roots else arm,h,
                                  heads["varied"] if arm in roots else fit.exp.BASE,groups)
        print(b,arm,"completed",flush=True)
    fit.exp.save(a.dest/(b+".json"),dict(backend=b,heads=heads,entries=results))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("root","source","trial","replay","joint","out","matched","pair","dest"):
        p.add_argument(k,type=Path)
    p.add_argument("action",choices=("fit","run","judge","audit",*fit.BACKENDS))
    p.add_argument("--model",type=Path,default=Path("models/qwen.gguf"))
    p.add_argument("--build",type=Path,default=Path("build"))
    a=p.parse_args()
    spec,training,history,fresh,earlier,heads=design(a)
    run=a.action=="run"
    if run:
        a.action="fit"
    if a.action=="fit":
        a.dest.mkdir(mode=0o700)
    heads["triple"]=prev.train_checked(a,spec,training)
    if run or a.action in fit.BACKENDS:
        for b in (fit.BACKENDS if run else [a.action]):
            collect(a,b,heads,history,fresh)
    if run or a.action in ("judge","audit"):
        from experiments.triple_decision import judge
        result=judge(a,heads,history,fresh,earlier,spec)
        if a.action=="audit":
            if result!=fit.read(a.dest,"results"):
                raise ValueError("decision changed")
        else:
            fit.exp.save(a.dest/"results.json",result)
        print("pass",result["passed"],flush=True)


if __name__=="__main__":
    main()
