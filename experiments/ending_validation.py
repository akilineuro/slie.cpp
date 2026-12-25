"""Test a frozen ending intervention on earlier answers and unseen names."""
import argparse
from pathlib import Path
import sys
import tempfile

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from experiments import ending_intervention as fit

gate,exp,read = fit.gate,fit.exp,fit.read
old,prior = gate.old,gate.prior
ARMS = ("base","gated","ending")
BANKS = {
    "original":("startup_bits","shutdown_bits","keypad plotter dialog radiator dockyard parser latch gimbal"),
    "reworded":("former_mask","latter_mask","carousel playlist tuner wallpaper sampler fence pebble chapter"),
    "unlimited":("saved_word","incoming_word","bookcase speaker tablet reticle moniker cushion parserbank compass"),
}


def groups():
    result = {}
    for label,(left,right,words) in BANKS.items():
        nouns = words.split()
        cls = gate.BANKS[label][0]
        for suffix,ops,patterns in (
            ("","^"*8,("changed_{}_flags","flipped_{}_bits","changed_{}_mask","toggled_{}_flags",
                       "changed_{}_options","modified_{}_bits","changed_{}_bits","{}_bit_changes")),
            ("_controls","&&&&||||",("common_{}_flags","shared_{}_bits","intersect_{}_flags",
                                      "overlapping_{}_bits","merged_{}_flags","combined_{}_bits",
                                      "union_of_{}_flags","{}_bit_union"))):
            result[label+suffix] = [cls(pattern.format(noun),left,right,op)
                for noun,pattern,op in zip(nouns,patterns,ops,strict=True)]
    return result


GROUPS = groups()
FRESH = sum(GROUPS.values(),[])


def protocol(out):
    known = gate.HISTORY+gate.FRESH
    reserved = {t.name.split("__")[-1].removeprefix("spec_").removeprefix("alt_") for t in known}
    used = {arg for t in known if isinstance(t,exp.Expression) for arg in (t.left,t.right)}
    clashes = [t.name for t in FRESH if t.name in reserved or t.left in used or t.right in used]
    if (clashes or len({t.name for t in FRESH})!=48 or
            len({t.prompt for t in FRESH+known})!=len(FRESH+known)):
        raise ValueError(f"overlapping tasks {clashes}")
    plan = read(out,"plan")
    return dict(model=plan["model"],adapters=dict(gated=plan["original"],ending=plan["diagnostic"]),
                policy=prior.POLICY,training=plan["training"],release=False,
                groups={k:[dict(name=t.name,prompt=t.prompt,target=t.target) for t in tasks]
                        for k,tasks in GROUPS.items()})


def judge(signed,confirmation,grouped,feedback,source,out):
    spec = protocol(out)
    names = [n for group in read(signed,"protocol")["training"].values() for n in group]
    if read(out,"protocol")!=spec or len(set(names))!=16 or names!=spec["training"]:
        raise ValueError("protocol or training mismatch")
    summary,failures = {},[]
    scores = read(out,"scores")
    for b in old.BACKENDS:
        base = {**prior.previous(signed,confirmation,grouped,b),**read(feedback,b)["base"]}
        a = old.correct(base,gate.HISTORY)
        prev = old.correct(read(source,b+"-history"),gate.HISTORY,read(source,b+"-history-traces"))
        historical = read(out,b+"-history")
        now = old.correct(historical,gate.HISTORY,read(out,b+"-history-traces"))
        calibration = read(out,"ending")[b]
        tasks = gate.FRESH+[prior.CASES[n] for n in names]
        feedback_pass = old.correct(calibration["rows"],tasks,calibration["traces"])
        if any(calibration["rows"][n]!=historical[n] for n in names):
            raise ValueError("inconsistent repair replay")
        source_base = old.correct(read(source,b)["base"],gate.FRESH,read(source,b+"-traces")["base"])
        missed = set(names)-(now-a)
        if missed or a-now or source_base-feedback_pass or fit.CASE not in feedback_pass:
            failures.append(b+" retention or repairs")
        rows,traces = read(out,b),read(out,b+"-traces")
        if set(rows)!=set(ARMS) or set(traces)!=set(ARMS):
            raise ValueError("missing generation")
        good = {k:old.correct(rows[k],FRESH,traces[k]) for k in ARMS}
        groups,issues = prior.compare_fresh(good,scores,GROUPS,arms=ARMS)
        failures.extend(b+" "+issue for issue in issues)
        summary[b] = dict(base=len(a),gated=len(prev),ending=len(now),losses=sorted(a-now),
                          lost_gains=sorted(prev-now),missed_repairs=sorted(missed),
                          calibration_losses=sorted(source_base-feedback_pass),groups=groups)
    return dict(summary=summary,failures=failures,passed=not failures,release=False)


def run(action,signed,confirmation,grouped,feedback,source,out,model,build):
    spec = protocol(out)
    if gate.manifest(feedback,source,model)!=read(source,"protocol"):
        raise ValueError("changed source")
    blob = fit.reproduce(source,out,model,build)
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp)/"ending.slie"
        path.write_bytes(blob)
        heads = dict(gated=(source/"gated.slie",spec["adapters"]["gated"]),
                     ending=(path,blob[-32:].hex()))
        if action=="history":
            gate.history(out,model,heads["ending"])
            return
        if action=="fresh":
            exp.save(out/"protocol.json",spec)
            for b in old.BACKENDS:
                rows,traces = {},{}
                with exp.Engine(model,backend=b,concurrency=24,kv_bytes=96<<20) as engine:
                    versions = {"base":0,**{k:engine._stage(*h,exp.BASE) for k,h in heads.items()}}
                    for arm,slot in versions.items():
                        rows[arm],traces[arm] = old.prior.measure(engine,slot,FRESH)
                exp.save(out/(b+".json"),rows)
                exp.save(out/(b+"-traces.json"),traces)
                print(b,"fresh complete",flush=True)
        if action in ("fresh","audit"):
            scores = old.paired_scores(build,model,heads,FRESH)
            if action=="fresh":
                exp.save(out/"scores.json",scores)
                return
            if read(out,"scores")!=scores:
                raise ValueError("score mismatch")
        result = judge(signed,confirmation,grouped,feedback,source,out)
        if action=="judge":
            exp.save(out/"results.json",result)
        elif read(out,"results")!=result:
            raise ValueError("judgment mismatch")
        print(action,result["failures"])


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action",choices=("history","fresh","judge","audit"))
    for key in ("signed","confirmation","grouped","feedback","source","out"):
        parser.add_argument(key,type=Path)
    parser.add_argument("--model",type=Path,default=Path("models/qwen.gguf"))
    parser.add_argument("--build",type=Path,default=Path("build"))
    run(**vars(parser.parse_args()))
