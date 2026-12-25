"""Joint replay of historical operator mistakes and witnessed first-operand errors."""
import argparse
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from experiments import triple_replay as trial, triple_decision as prior, token_traces

prev,fit,crossed = trial.prev,trial.fit,trial.crossed
SUN = ("sun_bits","moon_bits")


def panels():
    groups = {}
    changed = ("Give {}.",("the sum of the inputs","the product of the inputs",
                            "the signed difference of the inputs in their original order"))
    for i,noun in enumerate("avocado raspberry blueberry melon banana orange cherry mulberry".split()):
        for j,pair in enumerate((SUN,("sun_bits",("star_bits","cloud_bits")[i%2]))):
            keys = (("same","wording"),("operands","both"))[j]
            for k,rules in zip(keys,(prev.ORIGINAL,changed)):
                groups.setdefault(k,[]).extend(crossed.make("amount_"+noun,*pair,k,rules,prev.ARITH))
            k = ("bits","changed_bits")[j]
            groups.setdefault(k,[]).extend(crossed.make("derive_"+noun,*pair,k,crossed.CHANGED["flags"]))
    return groups


def correction_rows(a,tasks,entries,previous):
    # Historical losses are training data. The old prompts never count as transfer.
    lost = sorted({(k,n) for d in previous["devices"].values()
                   for k,ids in d["lost"]["historical"].items() for n in ids})
    targets = {}
    for k,n in lost:
        task = next(t for t in tasks[k] if t.name==n)
        if task.target!="-":
            continue
        observed = [prior.decision.classify(task,e["past_"+k]["rows"][n]) for e in entries]
        if "xor" not in observed:
            raise ValueError("expected an operator error")
        # Supervise through the operator. Free generation must supply the suffix.
        targets[n] = task.prompt, " "+task.left+" -"
    for t in tasks["recent_operands"]:
        if t.target=="-" and (t.left,t.right)==SUN:
            rows = [e["operands"]["rows"][t.name] for e in entries]
            if any(not r["ended"] or r["line"] not in (" sum(sun_bits) - sum(moon_bits)",
                       " moon_bits - sun_bits") for r in rows):
                raise ValueError("unmatched operand failure")
            targets[t.name] = t.prompt," sun_bits - moon_bits"
    texts = [text for prompt,suffix in targets.values() for text in (prompt,prompt+suffix)]
    ids = prev.batch_encode(a.build,a.model,texts)
    result = []
    for prompt,suffix in targets.values():
        prefix = ids[prompt]
        full = ids[prompt+suffix]
        if full[:len(prefix)]!=prefix or len(full)<=len(prefix):
            raise ValueError("unstable target boundary")
        result.append([len(prefix),*full])
    if len(result)!=33 or len(set(texts))!=66:
        raise ValueError("unexpected training coverage")
    return list(targets),result


def design(a):
    old = argparse.Namespace(**{**vars(a),"dest":a.triple,"action":"verify"})
    spec,training,history,recent,earlier,heads = trial.design(old)
    heads["triple"] = prev.train_checked(old,spec,training)
    previous = prior.judge(old,heads,history,recent,earlier,spec)
    if previous!=fit.read(a.triple,"results"):
        raise ValueError("prior decision changed")
    tasks = {**history,**{"recent_"+k:v for k,v in recent.items()}}
    entries = []
    for b in fit.BACKENDS:
        data = fit.read(a.triple,b)["entries"]
        token_traces.audit(a.build/"slie",a.model,data,fit.exp.LIMIT)
        entries.append(data["triple"])
    names,rows = correction_rows(a,tasks,entries,previous)
    fresh = panels()
    trial.pair.validate_split(tasks,fresh)
    protocol = dict(model=spec["model"],**heads,protected=29,release=False,
                    repairs=spec["repairs"]+names,
                    policy="Keep every previous success and recover all repairs. Preserve perfect cells. "
                           "Gain subtraction and complete arithmetic triples on changed operands over "
                           "both base and triple on each backend. Protect bitwise answers.",
                    tests={k:[vars(t) for t in batch] for k,batch in fresh.items()})
    return protocol,training[:3]+rows+training[3:],tasks,fresh,previous,heads


def train(a,spec,rows):
    root = a.dest/"head"
    count = len(spec["repairs"])
    if a.action in ("fit","audit"):
        prev.old.train(argparse.Namespace(**{**vars(a),"out":root}),spec,rows,count,added_rank=2)
    digest = prev.check(spec,root,a.model)
    if fit.exp.lines(rows)!=(root/"fit.ids").read_text():
        raise ValueError("training inputs changed")
    if a.action in ("fit","audit"):
        scores = prev.extension_scores.inspect(argparse.Namespace(parent=a.source/"varied"/"repair.slie",
            child=root/"repair.slie",inputs=root/"fit.ids",cli=a.build/"slie",model=a.model,repairs=count))
        if scores["added"]!=[481,7015] or any(v["verified_positions"]!=183 for v in scores["precision"].values()):
            raise ValueError("unexpected update")
        if a.action=="fit":
            fit.exp.save(root/"scores.json",scores)
        elif scores!=fit.read(root,"scores"):
            raise ValueError("score drift")
        print(scores,flush=True)
    return digest


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for k in ("root","source","trial","replay","joint","out","matched","pair","triple","dest"):
        parser.add_argument(k,type=Path)
    parser.add_argument("action",choices=("fit","audit","refit","verify","judge","run",*fit.BACKENDS))
    parser.add_argument("--model",type=Path,default=Path("models/qwen.gguf"))
    parser.add_argument("--build",type=Path,default=Path("build"))
    a=parser.parse_args()
    spec,rows,tasks,fresh,previous,heads=design(a)
    if a.action=="fit":
        a.dest.mkdir(mode=0o700)
    mode = argparse.Namespace(**{**vars(a),"action":"audit"}) if a.action=="refit" else a
    heads["order"]=train(mode,spec,rows)
    if a.action not in ("fit","refit"):
        from experiments.operand_judge import execute
        execute(a,spec,tasks,fresh,previous,heads)


if __name__=="__main__":
    main()
