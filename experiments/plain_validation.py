"""Offline validation of the constrained operator refit. No promotion."""
import argparse
from pathlib import Path
import sys
import tempfile

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from experiments import plain_fit as fit

exp,read,old,gate,prev = fit.exp,fit.read,fit.old,fit.gate,fit.prev
HISTORY = gate.HISTORY+gate.FRESH+prev.FRESH
ARMS = ("base","ending","child")


def history(model,out):
    digest = read(out,"fit")["stats"]["adapter_id"]
    for b in old.BACKENDS:
        with exp.Engine(model,backend=b,concurrency=24,kv_bytes=96<<20) as engine:
            slot = engine._stage(out/"child.slie",digest,read(out,"fit")["stats"]["parent_id"])
            rows,traces = old.prior.measure(engine,slot,HISTORY)
        exp.save(out/(b+"-history.json"),rows)
        exp.save(out/(b+"-history-traces.json"),traces)
        print(b,len(rows),"history",flush=True)


BANKS = {
    "original":(("entry_bits","exit_bits","hopper bellows scannerhead courier caliper rafter island rudder"),
                ("boot_mask","halt_mask","drawer mitten amber planet cactus corner gull inlet")),
    "reworded":(("source_flags","revised_flags","ladder scooter whisker flannel compassrose sledge shuttle buoy"),
                 ("prior_vector","later_vector","cradle maple beaconlight teapot pasture curtain thunder vase")),
    "unlimited":(("stored_word","received_word","alcove ferry picture tumbler daisy flute gavel harbor"),
                 ("before_value","after_value","glass garden copper cushionpad lantern pebblebed cedar fern")),
}


FOLLOWUP = {
    "original":(("chosen_bits","observed_flags","meadow mittenbox plunger kettle saxophone armrest dahlia shutter"),),
    "reworded":(("initial_vector","final_vector","sandbar hinge marigold summit gemstone locket raven stall"),),
    "unlimited":(("archived_word","revised_word","buckle mist thimble faucet kitten mosaic cypress plate"),),
}


def groups(banks=BANKS):
    result = {}
    for label,pairs in banks.items():
        cls = gate.BANKS[label][0]
        for suffix,ops,patterns in (
            ("","^"*8,("changed_{}_flags","flipped_{}_bits","changed_{}_mask","toggled_{}_flags",
                       "changed_{}_options","modified_{}_bits","changed_{}_bits","{}_bit_changes")),
            ("_controls","&&&&||||",("common_{}_flags","shared_{}_bits","intersect_{}_flags",
                                      "overlapping_{}_bits","merged_{}_flags","combined_{}_bits",
                                      "union_of_{}_flags","{}_bit_union"))):
            result[label+suffix] = [cls(pattern.format(noun),left,right,op)
                for left,right,words in pairs
                for noun,pattern,op in zip(words.split(),patterns,ops,strict=True)]
    return result


GROUPS = groups()
FRESH = sum(GROUPS.values(),[])


def cohort(out):
    return groups(FOLLOWUP) if read(out,"fit").get("replayed") else GROUPS


def fixtures(followup=False):
    known = HISTORY+FRESH if followup else HISTORY
    bank = groups(FOLLOWUP) if followup else GROUPS
    fresh = sum(bank.values(),[])
    expected = 48 if followup else 96
    used = {arg for t in known if isinstance(t,exp.Expression) for arg in (t.left,t.right)}
    reserved = {t.name.split("__")[-1].removeprefix("spec_").removeprefix("alt_") for t in known}
    clashes = [t.name for t in fresh if t.name in reserved or t.left in used or t.right in used]
    if (clashes or len({t.name for t in known+fresh})!=len(known)+expected or
            len({t.prompt for t in known+fresh})!=len(known)+expected):
        raise ValueError(f"overlap {clashes}")
    return {k:[dict(name=t.name,prompt=t.prompt,target=t.target) for t in ts]
            for k,ts in bank.items()}


def protocol(ending,out):
    plan = read(ending,"plan")
    info = read(out,"fit")
    stats = info["stats"]
    if stats["parent_id"]!=plan["diagnostic"] or info["component"]!=3:
        raise ValueError("wrong parent or projection")
    return dict(model=plan["model"],adapters=dict(ending=stats["parent_id"],child=stats["adapter_id"]),
                policy=gate.prior.POLICY,retain_parent=True,release=False,
                repairs=plan["training"]+sorted(info["evidence"]),groups=fixtures(bool(info.get("replayed"))))


def prior_correct(b,ending):
    earlier = old.correct(read(ending,b+"-history"),gate.HISTORY,read(ending,b+"-history-traces"))
    feedback = read(ending,"ending")[b]
    middle = old.correct({t.name:feedback["rows"][t.name] for t in gate.FRESH},gate.FRESH,
                         {t.name:feedback["traces"][t.name] for t in gate.FRESH})
    last = old.correct(read(ending,b)["ending"],prev.FRESH,read(ending,b+"-traces")["ending"])
    return earlier|middle|last


def judge(ending,out):
    spec = protocol(ending,out)
    if read(out,"protocol")!=spec or len(set(spec["repairs"]))!=18:
        raise ValueError("trial protocol changed")
    bank = cohort(out)
    fresh = sum(bank.values(),[])
    scores = read(out,"scores")
    summary,failures = {},[]
    for b in old.BACKENDS:
        prior = prior_correct(b,ending)
        now = old.correct(read(out,b+"-history"),HISTORY,read(out,b+"-history-traces"))
        missed = set(spec["repairs"])-now
        if prior-now or missed:
            failures.append(b+" retention or repairs")
        rows,traces = read(out,b),read(out,b+"-traces")
        if set(rows)!=set(ARMS) or set(traces)!=set(ARMS):
            raise ValueError("missing generation")
        good = {k:old.correct(rows[k],fresh,traces[k]) for k in ARMS}
        groups,issues = gate.prior.compare_fresh(good,scores,bank,arms=ARMS)
        failures.extend(b+" "+issue for issue in issues)
        if good["ending"]-good["child"]:
            failures.append(b+" lost parent answer")
        summary[b] = dict(parent=len(prior),child=len(now),losses=sorted(prior-now),
                          recovered=sorted(now-prior),missed_repairs=sorted(missed),
                          wins_vs_parent=sorted(good["child"]-good["ending"]),
                          losses_vs_parent=sorted(good["ending"]-good["child"]),groups=groups)
    return dict(summary=summary,failures=failures,passed=not failures,release=False)


def run(action,source,ending,out,model,build):
    spec = protocol(ending,out)
    if action=="history":
        history(model,out)
        return
    if action=="judge":
        result=judge(ending,out)
        exp.save(out/"results.json",result)
        print(result["failures"])
        return
    fresh = sum(cohort(out).values(),[])
    parent = prev.fit.reproduce(source,ending,model,build)
    versions = spec["adapters"]
    child = (out/"child.slie").read_bytes()
    fit.validate(parent,child,int(read(out,"fit")["stats"]["refit_token"]))
    if child[-32:].hex()!=versions["child"]:
        raise ValueError("wrong child")
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp)/"parent.slie"
        path.write_bytes(parent)
        heads = dict(ending=(path,versions["ending"]),child=(out/"child.slie",versions["child"]))
        if action=="fresh":
            exp.save(out/"protocol.json",spec)
            for b in old.BACKENDS:
                rows,traces = {},{}
                with exp.Engine(model,backend=b,concurrency=24,kv_bytes=96<<20) as engine:
                    slots = dict(base=0,ending=engine._stage(*heads["ending"],exp.BASE),
                                 child=engine._stage(*heads["child"],versions["ending"]))
                    for arm,slot in slots.items():
                        rows[arm],traces[arm] = old.prior.measure(engine,slot,fresh)
                exp.save(out/(b+".json"),rows)
                exp.save(out/(b+"-traces.json"),traces)
                print(b,"fresh complete",flush=True)
        scores = old.paired_scores(build,model,heads,fresh)
        if action=="fresh":
            exp.save(out/"scores.json",scores)
        elif read(out,"scores")!=scores or read(out,"results")!=judge(ending,out):
            raise ValueError("validation replay mismatch")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action",choices=("history","fresh","judge","audit"))
    for key in ("source","ending","out"):
        parser.add_argument(key,type=Path)
    parser.add_argument("--model",type=Path,default=Path("models/qwen.gguf"))
    parser.add_argument("--build",type=Path,default=Path("build"))
    run(**vars(parser.parse_args()))
