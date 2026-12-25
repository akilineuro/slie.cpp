"""Local synthetic CPU trial. No service, production approval or publication."""
import argparse
import csv
from dataclasses import asdict
import hashlib
import json
import math
from pathlib import Path
import resource
import statistics
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT/"python")]
from slie_cpp import Engine
from slie_cpp.deployment import BASE, Deployment, EvidenceRejected, Repair, ScopedEvidence, QualityProbe
from slie_cpp.locality import ContractScope
from experiments.contract_probe import batch_encode
from experiments.continuation import continuation
from experiments.locality_confirm import Unseen, vocab
from experiments.run_alignment import save
from experiments.wording_eval import check, measure, summary

SCOPE = "local-synthetic-regions"
NAMES = {
    "fit": ("mask_quail", "mask_slate", "mask_cypress", "mask_mint"),
    "primary": ("region_lotus", "region_wren", "region_sand", "region_iris"),
    "confirmation": ("bitset_jay", "bitset_bay", "bitset_maple", "bitset_cloud"),
}
FRESH = {
    "fit": NAMES["fit"],
    "primary": ("join_larch", "map_elm", "fold_jasmine", "pair_osprey"),
    "confirmation": ("compute_ash", "handle_coral", "unify_juniper", "blend_marten"),
}
POLICY = ("Reproduce training mistakes twice. Fit failed bitwise expressions only. "
          "Protect successful training examples. Require training repairs, zero losses, "
          "and at least one gain with mean canonical token NLL gain >= .01 in each "
          "rename bank. Require exact arithmetic fallback, independent native replay, "
          "p95 first token <= 2000 ms and process peak <= 4 GiB. Local trial only.")


def banks(names_by_bank=NAMES):
    family = vocab.training()[39:42]
    groups = {}
    for bank, names in names_by_bank.items():
        bits = [vocab.Task(name+"__"+t.name.split("__")[1], t.left, t.right, t.target)
                for name in names for t in family]
        controls = [Unseen(f"{name}__arithmetic_{i}", family[0].left, family[0].right, op)
                    for name in names for i, op in enumerate(vocab.prior.ARITH)]
        groups[bank] = bits
        groups[bank+"_controls"] = controls
    tasks = sum(groups.values(), [])
    if len(tasks)!=72 or any(len({getattr(t,field) for t in tasks})!=72 for field in ("name","prompt")):
        raise ValueError("overlapping splits")
    return groups


def encode(tasks, model, build):
    texts = [s for t in tasks for s in (t.prompt, t.prompt+continuation(t))]
    tokens = batch_encode(build, model, texts)
    rows = {}
    for t in tasks:
        prefix, full = tokens[t.prompt], tokens[t.prompt+continuation(t)]
        if not prefix or full[:len(prefix)]!=prefix or not check(t,continuation(t).rstrip("\n")):
            raise ValueError("invalid target")
        rows[t.name] = [len(prefix), *full]
    return rows


def fit(d, engine, model, build, out, groups, rows, unit_gap=False):
    tasks = groups["fit"]+groups["fit_controls"]
    first = measure(engine,0,tasks)
    if first!=measure(engine,0,tasks):
        raise ValueError("unstable training cases")
    repairs, replay = [], []
    for t in tasks:
        ok = first["rows"][t.name]["ok"]
        if t in groups["fit_controls"] and not ok:
            continue
        start,*ids = rows[t.name]
        record = Repair(SCOPE,time.time()+1800,start,tuple(ids),consent=True,
                        redacted=True,reproduced=True,verified=True,replay_only=ok)
        (replay if ok else repairs).append(d.collect(record))
    if len(repairs)<2 or not replay:
        raise ValueError("insufficient failures or replay")
    save(out/"training.json",dict(base=first,repairs=len(repairs),replay=len(replay)))
    return d.fit_sequence(build/"slie-fit",model,out/"local.slie",repairs,replay_keys=replay,unit_gap=unit_gap)


def read_losses(raw, rows, digest):
    reader = csv.DictReader(raw.splitlines(),delimiter="\t")
    result = {}
    for i,(name,record) in enumerate(rows.items()):
        losses = {"base":[],digest:[]}
        for pos in range(record[0],len(record)-1):
            for arm, values in losses.items():
                r = next(reader,None)
                if (not r or int(r["row"])!=i or int(r["position"])!=pos
                        or int(r["target"])!=record[pos+1] or r["adapter"]!=arm):
                    raise ValueError("score alignment mismatch")
                loss = float(r["nll"])
                if not math.isfinite(loss) or loss<0:
                    raise ValueError("invalid loss")
                values.append(loss)
        result[name] = statistics.fmean(losses["base"])-statistics.fmean(losses[digest])
    if next(reader,None) is not None:
        raise ValueError("extra score")
    return result


def outcomes(tasks, base, scoped, gains, control):
    before, after = set(summary(tasks,base)["passed"]), set(summary(tasks,scoped)["passed"])
    if control and base!=scoped:
        raise ValueError("fallback trace changed")
    return dict(count=len(tasks),base=len(before),scoped=len(after),wins=len(after-before),
                losses=len(before-after),mean_nll_gain=0.0 if control else
                statistics.fmean(gains[t.name] for t in tasks))


def evaluate(c,digest,groups,rows,out,model,build):
    table = ContractScope.from_prompts(digest,c.digest,SCOPE,[t.prompt for t in groups["fit"][:3]])
    def supported(t):
        return table.supports(t.prompt,model=digest,adapter=c.digest,scope=SCOPE)
    for bank,tasks in groups.items():
        if any(supported(t)==bank.endswith("_controls") for t in tasks):
            raise ValueError("unexpected routing")
    payload = "".join(" ".join(map(str,r))+"\n" for r in rows.values())
    raw = subprocess.check_output([build/"slie","compare-sequences",model,c.path],
                                  input=payload,text=True,timeout=300)
    gains = read_losses(raw,rows,c.digest)
    save(out/"nll-gains-global.json",gains)
    results, traces = {}, {}
    with Engine(model,slots=2048,concurrency=24) as worker:
        slot = worker._stage(c.path,c.digest,BASE)
        for bank,tasks in groups.items():
            control = bank.endswith("_controls")
            before = measure(worker,0,tasks)
            after = measure(worker,0 if control else slot,tasks)
            results[bank] = outcomes(tasks,before,after,gains,control)
            traces[bank] = dict(base=before,scoped=after)
            print(bank,results[bank],flush=True)
    save(out/"evaluation.json",dict(metrics=results,traces=traces))
    latencies = []
    with Engine(model,slots=512,concurrency=4) as worker:
        slot = worker._stage(c.path,c.digest,BASE)
        for bank,tasks in groups.items():
            for i in range(0,len(tasks),4):
                batch = tasks[i:i+4]
                start = time.monotonic()
                pending = {worker._submit(slot if supported(t) else 0,t.prompt,24):t for t in batch}
                received = {k:[] for k in pending}
                for _ in range(128):
                    for event in worker.tick():
                        key = event.id
                        if not received[key]:
                            latencies.append((time.monotonic()-start)*1000)
                        received[key].append([event.token,event.piece.hex(),event.finish])
                        if event.finish or b"\n" in event.piece:
                            if not event.finish and not worker.cancel(key):
                                raise ValueError("shadow cancellation failed")
                            t = pending.pop(key)
                            if received[key]!=traces[bank]["scoped"]["traces"][t.name]:
                                raise ValueError("shadow mismatch")
                    if not pending:
                        break
                if pending:
                    raise ValueError("shadow timeout")
    if len(latencies)!=len(rows):
        raise ValueError("shadow coverage")
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*(1 if sys.platform=="darwin" else 1024)
    training, primary, confirm = (results[k] for k in NAMES)
    retention = [results[k+"_controls"] for k in ("primary","confirmation")]
    e = ScopedEvidence(c.digest,BASE,SCOPE,time.time()+600,primary["count"],
                       primary["wins"]-primary["losses"],primary["mean_nll_gain"],
                       sum(x["count"] for x in retention),sum(x["losses"] for x in retention),
                       0.,sorted(latencies)[math.ceil(.95*len(latencies))-1],peak,
                       confirm["wins"]>0 and not confirm["losses"] and confirm["mean_nll_gain"]>=.01,
                       True,training["count"],training["wins"],training["losses"],primary["losses"],table)
    record = asdict(e)
    record["contracts"]["keys"] = sorted(key.hex() for key in table.keys)
    save(out/"evidence.json",dict(evidence=record,first_ms=latencies))
    return e,traces


def serve(d,c,e,groups,traces,out, *, limit=96):
    # Submit before staging and keep the queue populated across the decision.
    samples = [(bank,t) for bank in ("primary","confirmation")
               for pair in zip(groups[bank],groups[bank+"_controls"],strict=True)
               for t in pair]
    pending, timings = {}, []
    admitted = 0
    staged = False
    rolled_back = False
    phases = {"before":0,"checking":0,"canary":0,"live":0,"fallback":0}
    def submit(phase):
        nonlocal admitted
        bank,t = samples[admitted%len(samples)]
        control = admitted%2==1
        if control:
            bank += "_controls"
        started = time.monotonic()
        key = d.submit(t.prompt,6)
        version = d.workers[0].requests[key][0]
        if version and (control or phase not in ("canary","live")):
            raise ValueError("adapter outside authorized route")
        if phase=="live" and not control and not version:
            raise ValueError("missing active adapter")
        target = traces[bank]["scoped" if version else "base"]["traces"][t.name]
        target = [list(x) for x in target[:6]]
        if len(target)==6 and not target[-1][2]:
            target[-1][2] = "length"
        pending[key] = (target,started,phase,bool(version))
        phases[phase] += 1
        admitted += 1

    for _ in range(8):
        submit("before")
    try:
        d.stage(c,e)
        staged = True
    except EvidenceRejected:
        if d.stats()["quality_pending"] or d.stats()["canary"] or d.stats()["version"]!=BASE:
            raise ValueError("rejected candidate became visible")
    first = {}
    for _ in range(1024):
        for event in d.tick():
            target,start,phase,adapted = pending[event.id]
            now = time.monotonic()
            first.setdefault(event.id,1000*(now-start))
            if [event.token,event.piece.hex(),event.finish]!=target[event.generated-1]:
                raise ValueError("pinned response mismatch")
            if event.finish or b"\n" in event.piece:
                if event.generated!=len(target) or (not event.finish and not d.cancel(event.id)):
                    raise ValueError("incomplete response")
                timings.append(dict(phase=phase,adapter=adapted,first_ms=first.pop(event.id),
                                    complete_ms=1000*(now-start)))
                del pending[event.id]
        stats = d.stats()
        if stats["quality_failed"] and not rolled_back:
            # Only a genuine pre-canary mismatch is a clean rejection here.
            if (not staged or stats["rollbacks"]!=1 or stats["quality_failed"]!=1
                    or stats["quality_passed"] or any(row[3]=="canary" for row in d.audit())
                    or d.audit()[-1][3]!="quality-mismatch"):
                raise ValueError("unexpected monitor failure")
            rolled_back = True
        phase = ("live" if stats["version"]==c.digest else
                 "checking" if staged and stats["quality_pending"] else
                 "canary" if staged and not rolled_back else "fallback")
        while admitted<limit and len(pending)<8:
            submit(phase)
        if (staged and not rolled_back and phases["live"]>=32 and stats["quality_passed"]>=2
                and any(x[-1] for x in pending.values())):
            # Include a full queue of pinned requests even if every stream
            # in the preceding tick finished simultaneously.
            d.incident(c.digest)
            rolled_back = True
        if not pending and not stats["quality_pending"]:
            break
    stats = d.stats()
    if stats["quality_failed"]:
        if any(t["adapter"] for t in timings) or stats["quality_passed"]:
            raise ValueError("pre-canary mismatch exposed adapter")
        decision = "private probe rejected"
    else:
        if staged and stats["quality_passed"]<2:
            raise ValueError("incomplete quality checks")
        decision = "promoted then incident drill" if staged else "rejected"
    if (len(timings)!=limit or pending or stats["version"]!=BASE or stats["canary"]
            or any(stats[k] for k in ("quality_pending","active","queued","resident","reserved"))
            or not phases["fallback"] or (staged and (not rolled_back or stats["rollbacks"]!=1))):
        raise ValueError("incomplete trial")
    save(out/"decision.json",dict(decision=decision,
         phases=phases,timings=timings,stats=stats,audit=d.audit()))
    print("drained",len(timings),phases,flush=True)


PROBE_NAMES = ("map_birch", "fold_orchid", "join_copper")


def probe_tasks():
    return [vocab.Task(name+"__"+t.name.split("__")[1], t.left, t.right, t.target)
            for name in PROBE_NAMES for t in vocab.training()[39:42]]


def complete_probes(tasks,model,build, *, allow_extra_lf=False):
    rows = encode(tasks,model,build)
    return tuple(QualityProbe(t.prompt,len(rows[t.name])-1-rows[t.name][0],
                              continuation(t).encode(),allow_extra_lf=allow_extra_lf) for t in tasks)


def trial(out, model, build, unit_gap=False, answer_probes=False, allow_extra_lf=False):
    out.mkdir()
    groups = banks(FRESH if unit_gap else NAMES)
    tasks = sum(groups.values(), [])
    with model.open("rb") as f:
        digest = hashlib.file_digest(f,"sha256").hexdigest()
    probes = (complete_probes(probe_tasks(),model,build,allow_extra_lf=allow_extra_lf) if answer_probes else
              (QualityProbe(groups["fit"][0].prompt,1,b" incoming"),))
    limit = 256 if answer_probes else 96
    save(out/"protocol.json",dict(requests=limit,probes=[dict(prompt=p.prompt,limit=p.max_tokens,
         expected=p.expected.decode(),allow_extra_lf=p.allow_extra_lf) for p in probes],model=digest,policy=POLICY,scope=SCOPE,repair_gap=1.0 if unit_gap else .25,
         banks={k:[dict(prompt=t.prompt,name=t.name,target=t.target) for t in v] for k,v in groups.items()}))
    rows = encode(tasks,model,build)
    with Engine(model,slots=2048,concurrency=24) as engine:
        d = Deployment(engine,SCOPE,mode="auto",min_canaries=3,canary_every=2,
                       quality_probes=probes,
                       quality_every=8)
        c = fit(d,engine,model,build,out,groups,rows,unit_gap)
        print("fitted", c.digest,flush=True)
        save(out/"candidate.json",dict(digest=c.digest,parent=c.parent,scope=c.scope))
        evidence,traces = evaluate(c,digest,groups,rows,out,model,build)
        serve(d,c,evidence,groups,traces,out,limit=limit)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out",type=Path)
    parser.add_argument("--unit-gap",action="store_true",help="test a one-logit margin on fresh names")
    parser.add_argument("--answer-probes",action="store_true",help="require nine complete held-out expressions")
    parser.add_argument("--allow-extra-lf",action="store_true",help="accept additional trailing LF bytes")
    args = parser.parse_args()
    if args.allow_extra_lf and not args.answer_probes:
        parser.error("--allow-extra-lf requires --answer-probes")
    trial(args.out,ROOT/"models/qwen.gguf",ROOT/"build",args.unit_gap,args.answer_probes,args.allow_extra_lf)
