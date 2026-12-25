"""Hold verified examples fixed and change the spelling of the corrected line."""
import argparse
import hashlib
import math
from pathlib import Path
import statistics
import subprocess
import sys
import tempfile
import time

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from experiments import confirm_signed as prior
from experiments.mask_constants import prove

trial,exp,read = prior.trial,prior.exp,prior.read
BACKENDS = ("metal","cpu")
ARMS = ("base","signed","grouped")


def encode(build,model,t,grouped):
    line = exp.answer(t)
    if grouped:
        line = " ("+line.strip()+")"
    if prove(t,dict(line=line,ended=True))["status"]!="correct":
        raise ValueError("invalid reference")
    prompt = exp.encode(build,model,t.prompt)
    full = exp.encode(build,model,t.prompt+line+"\n")
    if full[:len(prompt)]!=prompt or not 1<len(full)-len(prompt)<=exp.LIMIT:
        raise ValueError("unstable prompt boundary")
    return [len(prompt),*full]


def payload(source,mixed,model,build):
    spec = read(source,"protocol")
    if trial.plan(mixed,model,build)!={**spec,"arms":tuple(spec["arms"])}:
        raise ValueError("changed signed protocol")
    data = (source/"fit.txt").read_bytes().splitlines(keepends=True)
    names = [n for bank in spec["training"].values() for n in bank]
    replay = len(trial.old.REPLAY)+len(spec["replay"])
    if len(data)!=len(names)+replay:
        raise ValueError("example count")
    for i,name in enumerate(names):
        t = trial.CASES[name]
        if data[i]!=exp.lines([encode(build,model,t,False)]).encode():
            raise ValueError("changed training example")
        data[i] = exp.lines([encode(build,model,t,True)]).encode()
    expected = (mixed/"fit.txt").read_bytes().splitlines(keepends=True)[len(names):]
    for n,line in sorted(spec["replay"].items()):
        prompt = trial.CASES[n].prompt
        expected.append(exp.lines([[len(exp.encode(build,model,prompt)),
                                    *exp.encode(build,model,prompt+line+"\n")]]).encode())
    if data[-replay:]!=expected:
        raise ValueError("changed replay")
    return b"".join(data),replay,spec


def fit(source,mixed,out,model,build):
    data,replay,spec = payload(source,mixed,model,build)
    (out/"fit.txt").write_bytes(data)
    file = out/"grouped.slie"
    start = time.monotonic()
    raw = subprocess.check_output([build/"slie-fit",model,file,"--sequence-margin","--dual-precision",
            "--recompute-logits","--protect-last",str(replay),"--suppress-first",str(spec["suppress"])],input=data,timeout=360)
    stats = dict(line.split("\t") for line in raw.decode().splitlines())
    print("fit seconds",time.monotonic()-start,stats,flush=True)
    blob = file.read_bytes()
    if (blob[:8]!=b"SLIESGN1" or blob[24:56].hex()!=spec["model"] or blob[88:120]!=bytes(32)
        or hashlib.sha256(blob[:-32]).digest()!=blob[-32:] or blob[-32:].hex()!=stats["adapter_id"]
        or float(stats["max_protected_logit_drift"])!=0 or not float(stats["min_guard_margin"])>=.99999
        or stats["guarded_targets"]!=read(source,"signed-fit")["guarded_targets"]):
        raise ValueError("invalid fit")
    exp.save(out/"grouped-fit.json",stats)
    return file,stats["adapter_id"]


def history(out,model,head):
    for backend in BACKENDS:
        with exp.Engine(model,backend=backend,concurrency=24,kv_bytes=96<<20) as engine:
            slot = engine._stage(*head,exp.BASE)
            rows,traces = prior.measure(engine,slot,trial.ALL+prior.ALL)
        exp.save(out/(backend+"-history.json"),rows)
        exp.save(out/(backend+"-history-traces.json"),traces)
        print(backend,len(rows),"historical outputs",flush=True)

# Both held-out groups are fixed before generation. No retuning between groups.
BANKS = {
    "primary": (trial.old.confirm.Paraphrase,exp.tasks("stored_bits","arriving_bits",
        "changed_roster_flags flipped_circuit_bits changed_routing_mask toggled_marker_flags "
        "changed_pane_bits modified_relay_flags latch_bit_changes changed_output_ports",
        "common_roster_flags shared_circuit_bits overlapping_latch_bits intersect_relay_flags",
        "combined_roster_flags merged_circuit_bits union_of_latch_bits combine_relay_flags")),
    "confirmation": (prior.Reworded,exp.tasks("baseline_bits","revised_bits",
        "changed_patch_flags flipped_matrix_bits modified_preset_mask changed_bundle_flags "
        "changed_bank_options toggled_mixer_bits modified_beacon_flags tracker_bit_changes",
        "shared_patch_flags common_matrix_bits intersect_beacon_flags overlapping_tracker_bits",
        "merged_patch_flags combined_matrix_bits join_beacon_flags tracker_bit_union"))}
GROUPS = {}
for label,(cls,tasks) in BANKS.items():
    for suffix,subset in (("",tasks[:8]),("_controls",tasks[8:])):
        GROUPS[label+suffix] = [cls(t.name,t.left,t.right,t.target) for t in subset]
FRESH = sum(GROUPS.values(),[])
HISTORY = trial.ALL+prior.ALL


def protocol(source,confirmation,out,model):
    names = {t.name.split("__")[-1].removeprefix("spec_").removeprefix("alt_") for t in HISTORY}
    args = {x for t in HISTORY if isinstance(t,exp.Expression) for x in (t.left,t.right)}
    if (any(t.name in names or t.left in args or t.right in args for t in FRESH)
        or len(set(t.name for t in FRESH))!=len(FRESH) or len(set(t.prompt for t in FRESH))!=len(FRESH)):
        raise ValueError("fixture overlap")
    digests = dict(signed=read(source,"signed-fit")["adapter_id"],grouped=read(out,"grouped-fit")["adapter_id"])
    checkpoint = exp.protocol(model)["model"]
    if (read(confirmation,"protocol")["adapters"]["signed"]!=digests["signed"]
        or read(confirmation,"protocol")["checkpoint"]!=checkpoint or read(source,"protocol")["model"]!=checkpoint):
        raise ValueError("wrong history")
    return dict(model=checkpoint,adapters=digests,source=source.name,confirmation=confirmation.name,
        policy=dict(min_repairs_per_bank=1,min_wins_per_bank=1,max_losses=0,
                    min_pair_nll_gain=.01,max_control_increase=.02),
        groups={g:[dict(name=t.name,prompt=t.prompt,target=t.target) for t in tasks] for g,tasks in GROUPS.items()})


def paired_scores(build,model,heads,tasks=FRESH):
    ids = [encode(build,model,t,grouped) for t in tasks for grouped in (False,True)]
    raw = subprocess.check_output([build/"slie","compare-sequences",model,*[p for p,_ in heads.values()]],
                                  input=exp.lines(ids),text=True,timeout=600)
    losses = exp.check_scores(raw,ids,{"base":"base",**{k:v for k,(_,v) in heads.items()}})
    return {k:{t.name:[row[j]*(len(ids[j])-1-ids[j][0]) for j in (2*i,2*i+1)]
               for i,t in enumerate(tasks)} for k,row in losses.items()}


def evaluate(source,confirmation,out,model,build):
    spec = protocol(source,confirmation,out,model)
    exp.save(out/"protocol.json",spec)
    heads = {k:((source if k=="signed" else out)/(k+".slie"),v) for k,v in spec["adapters"].items()}
    for b in BACKENDS:
        rows,traces = {},{}
        with exp.Engine(model,backend=b,concurrency=24,kv_bytes=96<<20) as engine:
            for k,slot in {"base":0,**{k:engine._stage(*h,exp.BASE) for k,h in heads.items()}}.items():
                rows[k],traces[k] = prior.measure(engine,slot,FRESH)
        exp.save(out/(b+".json"),rows)
        exp.save(out/(b+"-traces.json"),traces)
        print(b,"fresh done",flush=True)
    exp.save(out/"scores.json",paired_scores(build,model,heads))


def pair_nll(values):
    # The two exact newline-terminated token sequences are disjoint events.
    if len(values)!=2 or not all(type(x) in (int,float) and 0<=x<math.inf for x in values):
        raise ValueError("invalid reference losses")
    a,b = sorted(values)
    loss = a-math.log1p(math.exp(a-b))
    if loss < -1e-6:
        raise ValueError("invalid joint probability")
    return loss


def correct(rows,tasks,traces=None):
    from experiments.audit_signed import check_trace
    names = {t.name for t in tasks}
    if set(rows)!=names or (traces is not None and set(traces)!=names):
        raise ValueError("incomplete generation")
    passed = set()
    for t in tasks:
        r = rows[t.name]
        if (type(r["ended"]) is not bool or type(r["tokens"]) is not int or not 1<=r["tokens"]<=exp.LIMIT
            or r["ok"] is not (r["ended"] and prior.verify(t,r["line"]))):
            raise ValueError("bad completion")
        if traces is not None:
            check_trace(r,traces[t.name])
        if (prove(t,r)["status"]=="correct" if isinstance(t,exp.Expression) else r["ok"]):
            passed.add(t.name)
    return passed


def judge(source,confirmation,out,model):
    spec = protocol(source,confirmation,out,model)
    if read(out,"protocol")!=spec:
        raise ValueError("changed experiment")
    selected = read(source,"protocol")["training"]
    trial.old.validate_witnesses({"cpu":read(source,"cpu")},selected)
    scores = read(out,"scores")
    if set(scores)!=set(ARMS) or any(set(d)!={t.name for t in FRESH} for d in scores.values()):
        raise ValueError("missing scores")
    losses = {k:{n:pair_nll(v) for n,v in d.items()} for k,d in scores.items()}
    policy = spec["policy"]
    failures,summary = [],{}
    for b in BACKENDS:
        base = {**read(source,b)["base"],**read(confirmation,b)["base"]}
        old = correct(base,HISTORY)
        new = correct(read(out,b+"-history"),HISTORY,read(out,b+"-history-traces"))
        repairs = {k:len(set(v)&(new-old)) for k,v in selected.items()}
        if old-new or min(repairs.values())<policy["min_repairs_per_bank"]:
            failures.append(b+" retention or repairs")
        report = summary[b] = dict(historical_base=len(old),historical_candidate=len(new),
            losses=sorted(old-new),repairs=repairs,groups={})
        rows,traces = read(out,b),read(out,b+"-traces")
        if set(rows)!=set(ARMS) or set(traces)!=set(ARMS):
            raise ValueError("missing arms")
        good = {k:correct(rows[k],FRESH,traces[k]) for k in ARMS}
        for g,tasks in GROUPS.items():
            names = {t.name for t in tasks}
            a,c = good["base"]&names,good["grouped"]&names
            gain = statistics.fmean(losses["base"][t.name]-losses["grouped"][t.name] for t in tasks)
            report["groups"][g] = dict(counts={k:len(v&names) for k,v in good.items()},
                wins=sorted(c-a),losses=sorted(a-c),pair_nll_gain=gain)
            if (a-c or (g in BANKS and len(c-a)<policy["min_wins_per_bank"])
                or gain<(policy["min_pair_nll_gain"] if g in BANKS else -policy["max_control_increase"])):
                failures.append(b+" "+g)
    return dict(summary=summary,failures=failures,passed=not failures)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("mixed","signed","confirmation"):
        parser.add_argument(name,type=Path)
    parser.add_argument("--model",type=Path,default=Path("models/qwen.gguf"))
    parser.add_argument("--build",type=Path,default=Path("build"))
    parser.add_argument("--audit",type=Path)
    args = parser.parse_args()
    if args.audit:
        out = args.audit
        with tempfile.TemporaryDirectory() as tmp:
            replay = Path(tmp)
            fit(args.signed,args.mixed,replay,args.model,args.build)
            for name in ("fit.txt","grouped.slie","grouped-fit.json"):
                if (out/name).read_bytes()!=(replay/name).read_bytes():
                    raise ValueError("refit mismatch "+name)
        heads = {k:(root/(k+".slie"),read(root,k+"-fit")["adapter_id"])
                 for k,root in (("signed",args.signed),("grouped",out))}
        if paired_scores(args.build,args.model,heads)!=read(out,"scores"):
            raise ValueError("paired scores changed")
        if judge(args.signed,args.confirmation,out,args.model)!=read(out,"results"):
            raise ValueError("decision mismatch")
        print("refit, traces and decision matched")
    else:
        out = Path(tempfile.mkdtemp(dir="runs",prefix="grouped-"))
        print(out,flush=True)
        head = fit(args.signed,args.mixed,out,args.model,args.build)
        evaluate(args.signed,args.confirmation,out,args.model,args.build)
        history(out,args.model,head)
        result = judge(args.signed,args.confirmation,out,args.model)
        exp.save(out/"results.json",result)
        print(result["failures"])
