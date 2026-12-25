"""Rehearse verified prior answers after a rejected grouped-expression fit."""
import argparse
import hashlib
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from experiments import grouped_expression as old
from experiments.mask_constants import prove

exp,read = old.exp,old.read
HISTORY = old.HISTORY+old.FRESH
CASES = {t.name:t for t in HISTORY}


def previous(signed,confirmation,grouped,b):
    return {**read(signed,b)["base"],**read(confirmation,b)["base"],**read(grouped,b)["base"]}


def feedback(task,base,changed):
    if not isinstance(task,exp.Expression) or prove(task,base)["status"]!="correct":
        raise ValueError("unverified replay answer")
    outcome = prove(task,changed)
    if outcome["status"]=="correct":
        raise ValueError("expected lost answer")
    # Only the independently proven base line is replayed. Unsupported
    # replacements count against retention without being labelled wrong.
    return dict(line=base["line"],replacement=outcome)


def prepare(signed,confirmation,grouped,mixed,model,build):
    report = old.judge(signed,confirmation,grouped,model)
    if report!=read(grouped,"results") or report["passed"]:
        raise ValueError("expected a reproducible rejection")
    data,count,spec = old.payload(signed,mixed,model,build)
    if data!=(grouped/"fit.txt").read_bytes():
        raise ValueError("changed repair input")
    guards = {}
    for b in old.BACKENDS:
        base = previous(signed,confirmation,grouped,b)
        rows = {**read(grouped,b+"-history"),**read(grouped,b)["grouped"]}
        for n in sorted(old.correct(base,HISTORY)-old.correct(rows,HISTORY)):
            guards.setdefault(n,{})[b] = feedback(CASES[n],base[n],rows[n])
    if not guards:
        raise ValueError("missing regression evidence")
    extra = []
    for n,entries in sorted(guards.items()):
        prompt = CASES[n].prompt
        ids = exp.encode(build,model,prompt)
        for line in sorted({v["line"] for v in entries.values()}):
            full = exp.encode(build,model,prompt+line+"\n")
            if full[:len(ids)]!=ids or not 1<len(full)-len(ids)<=exp.LIMIT:
                raise ValueError("unstable replay boundary")
            extra.append([len(ids),*full])
    return data+exp.lines(extra).encode(),count+len(extra),guards,spec


def fit(signed,confirmation,grouped,mixed,out,model,build):
    data,count,guards,spec = prepare(signed,confirmation,grouped,mixed,model,build)
    exp.save(out/"guards.json",guards)
    (out/"fit.txt").write_bytes(data)
    file = out/"guarded.slie"
    start = time.monotonic()
    raw = subprocess.check_output([build/"slie-fit",model,file,"--sequence-margin","--dual-precision",
            "--recompute-logits","--protect-last",str(count),"--suppress-first",str(spec["suppress"])],
            input=data,timeout=600)
    stats = dict(line.split("\t") for line in raw.decode().splitlines())
    blob = file.read_bytes()
    guarded = 2*sum(len(row.split())-1-int(row.split()[0]) for row in data.splitlines()[-count:])
    if (blob[:8]!=b"SLIESGN1" or blob[24:56].hex()!=spec["model"] or blob[88:120]!=bytes(32)
        or hashlib.sha256(blob[:-32]).digest()!=blob[-32:] or blob[-32:].hex()!=stats["adapter_id"]
        or float(stats["max_protected_logit_drift"])!=0 or not float(stats["min_guard_margin"])>=.99999
        or int(stats["guarded_targets"])!=guarded or stats["targets"]!=read(grouped,"grouped-fit")["targets"]):
        raise ValueError("invalid fit")
    exp.save(out/"guarded-fit.json",stats)
    print("fit seconds",time.monotonic()-start,stats,flush=True)
    return file,stats["adapter_id"]


def history(out,model,head):
    for b in old.BACKENDS:
        with exp.Engine(model,backend=b,concurrency=24,kv_bytes=96<<20) as engine:
            rows,traces = old.prior.measure(engine,engine._stage(*head,exp.BASE),HISTORY)
        exp.save(out/(b+"-history.json"),rows)
        exp.save(out/(b+"-history-traces.json"),traces)
        print(b,len(rows),"history",flush=True)


class Unlimited(exp.Expression):
    @property
    def prompt(self):
        rule = {"^":"exactly one input has","&":"both inputs have","|":"at least one input has"}[self.target]
        return (f"def {self.name}({self.left}: int, {self.right}: int) -> int:\n"
                f'    """Return the integer with ones wherever {rule} a one. Preserve all bit positions."""\n    return')


BANKS = {
    "original":(old.trial.old.confirm.Paraphrase,exp.tasks("archived_bits","current_bits",
        "changed_scanner_flags flipped_terminal_bits changed_palette_mask toggled_beam_flags "
        "changed_viewport_bits modified_panel_options changed_editor_flags stencil_bit_changes",
        "common_scanner_flags shared_terminal_bits overlapping_palette_bits intersect_beam_flags",
        "combined_scanner_flags merged_terminal_bits union_of_palette_bits combine_beam_flags")),
    "reworded":(old.prior.Reworded,exp.tasks("reference_bits","observed_bits",
        "changed_scoreboard_flags flipped_grid_bits changed_transport_mask toggled_antenna_flags "
        "changed_stream_options modified_keypad_bits changed_camera_flags badge_bit_changes",
        "common_scoreboard_flags shared_grid_bits intersect_transport_flags overlapping_badge_bits",
        "merged_scoreboard_flags combined_grid_bits union_of_transport_flags badge_bit_union")),
    "unlimited":(Unlimited,exp.tasks("original_word","updated_word",
        "changed_controller_flags flipped_renderer_bits changed_toolbox_mask toggled_tracker_flags "
        "changed_buffer_options modified_queue_bits changed_anchor_flags window_bit_changes",
        "common_controller_flags shared_renderer_bits intersect_toolbox_flags overlapping_window_bits",
        "merged_controller_flags combined_renderer_bits union_of_toolbox_flags window_bit_union"))}
GROUPS = {}
for label,(cls,tasks) in BANKS.items():
    for suffix,subset in (("",tasks[:8]),("_controls",tasks[8:])):
        GROUPS[label+suffix] = [cls(t.name,t.left,t.right,t.target) for t in subset]
FRESH = sum(GROUPS.values(),[])
ARMS = ("base","grouped","guarded")
POLICY = dict(min_per_unsaturated=1,min_unsaturated=2,min_nll_gain=.01,max_nll_increase=.02,
              max_losses=0,require_all_repairs=True)


def manifest(grouped,out,model):
    names = {t.name.split("__")[-1].removeprefix("spec_").removeprefix("alt_") for t in HISTORY}
    args = {x for t in HISTORY if isinstance(t,exp.Expression) for x in (t.left,t.right)}
    if (len(CASES)!=len(HISTORY) or any(t.name in names or t.left in args or t.right in args for t in FRESH)
        or len(set(t.name for t in FRESH))!=len(FRESH) or len(set(t.prompt for t in FRESH))!=len(FRESH)):
        raise ValueError("overlap with historical tasks")
    model_id = exp.protocol(model)["model"]
    heads = {}
    for label,root in (("grouped",grouped),("guarded",out)):
        blob = (root/(label+".slie")).read_bytes()
        digest = read(root,label+"-fit")["adapter_id"]
        if (blob[24:56].hex()!=model_id or blob[-32:].hex()!=digest or
            hashlib.sha256(blob[:-32]).digest()!=blob[-32:]):
            raise ValueError("artifact mismatch")
        heads[label] = digest
    return dict(model=model_id,adapters=heads,policy=POLICY,
                groups={g:[dict(name=t.name,prompt=t.prompt,target=t.target) for t in group]
                        for g,group in GROUPS.items()})


def evaluate(grouped,out,model,build):
    spec = manifest(grouped,out,model)
    exp.save(out/"protocol.json",spec)
    heads = {k:((grouped if k=="grouped" else out)/(k+".slie"),v) for k,v in spec["adapters"].items()}
    for b in old.BACKENDS:
        rows,traces = {},{}
        with exp.Engine(model,backend=b,concurrency=24,kv_bytes=96<<20) as engine:
            for k,slot in {"base":0,**{k:engine._stage(*h,exp.BASE) for k,h in heads.items()}}.items():
                rows[k],traces[k] = old.prior.measure(engine,slot,FRESH)
        exp.save(out/(b+".json"),rows)
        exp.save(out/(b+"-traces.json"),traces)
        print(b,"fresh done",flush=True)
    exp.save(out/"scores.json",old.paired_scores(build,model,heads,FRESH))


def compare_fresh(good,scores,groups=GROUPS,*,arms=ARMS):
    candidate = arms[-1]
    names = {t.name for group in groups.values() for t in group}
    if (set(good)!=set(arms) or set(scores)!=set(arms) or set(groups)!=set(GROUPS)
        or any(not s<=names for s in good.values()) or any(set(s)!=names for s in scores.values())):
        raise ValueError("missing arms or scores")
    nll = {k:{n:old.pair_nll(v) for n,v in rows.items()} for k,rows in scores.items()}
    results,failures = {},[]
    opportunities = 0
    for g,tasks in groups.items():
        keys = {t.name for t in tasks}
        a,c = good["base"]&keys,good[candidate]&keys
        target = g in BANKS and bool(keys-a)
        opportunities += int(target)
        gain = statistics.fmean(nll["base"][t.name]-nll[candidate][t.name] for t in tasks)
        results[g] = dict(counts={k:len(v&keys) for k,v in good.items()},
                          wins=sorted(c-a),losses=sorted(a-c),pair_nll_gain=gain)
        if (len(a-c)>POLICY["max_losses"] or (target and len(c-a)<POLICY["min_per_unsaturated"])
            or gain<(POLICY["min_nll_gain"] if target else -POLICY["max_nll_increase"])):
            failures.append(g)
    if opportunities<POLICY["min_unsaturated"]:
        failures.append("insufficient unsaturated groups")
    return results,failures


def judge(signed,confirmation,grouped,out,model):
    if read(out,"protocol")!=manifest(grouped,out,model):
        raise ValueError("changed protocol")
    training = read(signed,"protocol")["training"]
    guards = read(out,"guards")
    scores = read(out,"scores")
    summary,failures = {},[]
    for b in old.BACKENDS:
        base = previous(signed,confirmation,grouped,b)
        original = {**read(grouped,b+"-history"),**read(grouped,b)["grouped"]}
        rows = read(out,b+"-history")
        a = old.correct(base,HISTORY)
        rejected = old.correct(original,HISTORY)
        c = old.correct(rows,HISTORY,read(out,b+"-history-traces"))
        if {n for n,v in guards.items() if b in v}!=a-rejected:
            raise ValueError("guard coverage")
        for n in a-rejected:
            if guards[n][b]!=feedback(CASES[n],base[n],original[n]):
                raise ValueError("changed regression witness")
        missed = sorted({n for bank in training.values() for n in bank}-(c-a))
        if len(a-c)>POLICY["max_losses"]:
            failures.append(b+" retention")
        if missed and POLICY["require_all_repairs"]:
            failures.append(b+" missed training repairs")
        fresh,traces = read(out,b),read(out,b+"-traces")
        if set(fresh)!=set(ARMS) or set(traces)!=set(ARMS):
            raise ValueError("missing version")
        good = {k:old.correct(fresh[k],FRESH,traces[k]) for k in ARMS}
        groups,issues = compare_fresh(good,scores)
        failures.extend(b+" "+g for g in issues)
        summary[b] = dict(historical_base=len(a),historical_grouped=len(rejected),
            historical_candidate=len(c),losses=sorted(a-c),recovered=sorted((a-rejected)&c),
            counterexamples={n:prove(CASES[n],rows[n]) for n in sorted(a-c)
                             if isinstance(CASES[n],exp.Expression)},
            missed_repairs=missed,groups=groups)
    return dict(summary=summary,failures=failures,passed=not failures)


def audit(signed,confirmation,grouped,mixed,out,model,build):
    with tempfile.TemporaryDirectory() as tmp:
        fit(signed,confirmation,grouped,mixed,Path(tmp),model,build)
        for name in ("guards.json","fit.txt","guarded.slie","guarded-fit.json"):
            if (out/name).read_bytes()!=(Path(tmp)/name).read_bytes():
                raise ValueError("refit mismatch "+name)
    spec = manifest(grouped,out,model)
    heads = {k:((grouped if k=="grouped" else out)/(k+".slie"),v) for k,v in spec["adapters"].items()}
    if old.paired_scores(build,model,heads,FRESH)!=read(out,"scores"):
        raise ValueError("scores changed")
    if judge(signed,confirmation,grouped,out,model)!=read(out,"results"):
        raise ValueError("decision changed")
    for b in old.BACKENDS:
        tasks = [CASES[n] for n in sorted(read(out,"guards"))]+FRESH
        with exp.Engine(model,backend=b,concurrency=8,queue_limit=32,kv_bytes=96<<20) as engine:
            rows,traces = old.prior.measure(engine,engine._stage(*heads["guarded"],exp.BASE),tasks[::-1])
        for suffix,actual in (("",rows),("-traces",traces)):
            expected = {**read(out,b+"-history"+suffix),**read(out,b+suffix)["guarded"]}
            if actual!={t.name:expected[t.name] for t in tasks}:
                raise ValueError("reversed generation mismatch "+b+suffix)
    print("refit, scores, traces, reversed generations and decision matched")


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("signed","confirmation","grouped","mixed"):
        parser.add_argument(name,type=Path)
    parser.add_argument("--model",type=Path,default=Path("models/qwen.gguf"))
    parser.add_argument("--build",type=Path,default=Path("build"))
    parser.add_argument("--audit",type=Path)
    args = parser.parse_args()
    roots = (args.signed,args.confirmation,args.grouped,args.mixed)
    if args.audit:
        audit(*roots,args.audit,args.model,args.build)
    else:
        out = Path(tempfile.mkdtemp(dir="runs",prefix="retention-feedback-"))
        print(out,flush=True)
        head = fit(*roots,out,args.model,args.build)
        evaluate(args.grouped,out,args.model,args.build)
        history(out,args.model,head)
        result = judge(*roots[:3],out,args.model)
        exp.save(out/"results.json",result)
        print(result["failures"])
