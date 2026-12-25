"""One offline retry with verified regression feedback and a new evaluation set."""
import argparse
import json
from pathlib import Path
import sys
import tempfile

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from experiments import broad_replay as previous
from experiments.audit_sequence import check
from experiments.mask_semantics import classify

old=previous.old
exp=old.exp
read=previous.read
BANKS={
 "primary":exp.tasks("before_bits","after_bits",
    "modified_router_bits toggled_strip_bits bits_changed_in_group changed_lock_flags "
    "detect_changed_inputs flipped_led_positions toggled_slot_flags changed_sample_bits",
    "common_router_flags shared_strip_bits common_lock_flags shared_sample_bits",
    "union_router_flags merged_strip_bits combined_lock_flags union_sample_bits"),
 "transfer":exp.tasks("base_mask","updated_mask",
    "changed_block_flags modified_window_bits feature_switch_bits console_bit_changes "
    "changed_path_flags flipped_profile_bits toggled_option_mask buffer_flag_delta",
    "shared_block_flags common_window_bits profile_flags_in_both common_option_mask",
    "union_block_flags all_window_bits profile_flags_in_either combined_option_mask")}
GROUPS={}
for label,bank in BANKS.items():
    for suffix,tasks in (("",bank[:8]),("_controls",bank[8:])):
        GROUPS[label+suffix]=[old.prev.Contract("spec_"+t.name,t.left,t.right,t.target) for t in tasks]
FRESH=sum(GROUPS.values(),[])
ALL=FRESH+previous.ALL
BY_NAME={t.name:t for t in ALL}
SCORED=FRESH+previous.SCORED
EXTRA={**previous.EXTRA,**{"coverage_"+k:v for k,v in previous.GROUPS.items() if k.endswith("controls")}}


def feedback(rows):
    """Recover base answers only from jointly witnessed, reproducible regressions."""
    if set(rows)!={"cpu","metal"}:
        raise ValueError("backend coverage")
    losses={}
    for b,versions in rows.items():
        found={}
        if set(versions)!={"base","sequence"} or any(set(v)!=set(old.BY_NAME) for v in versions.values()):
            raise ValueError("incomplete regression input")
        for n,t in old.BY_NAME.items():
            a,c=versions["base"][n],versions["sequence"][n]
            if not isinstance(t,exp.Expression):
                if a["ok"] and not c["ok"]:
                    raise ValueError("unresolved general regression")
                continue
            if check(t,a)!="correct" or check(t,c)=="correct":
                continue
            w=classify(t,c)
            if classify(t,a)["status"]!="correct" or w["status"]!="wrong" or check(t,c)!="wrong":
                raise ValueError("unresolved regression "+n)
            if n in old.REPLAY or a["line"]!=exp.answer(t):
                raise ValueError("ambiguous or already protected "+n)
            found[n]=dict(correct=a["line"],rejected=c["line"],witness=w)
        losses[b]=found
    if not losses["cpu"] or losses["cpu"]!=losses["metal"]:
        raise ValueError("no matching regression set")
    return losses["cpu"]


def plan(source,broad,model):
    if read(broad,"protocol")!=previous.protocol(source,model):
        raise ValueError("wrong trial")
    evidence=feedback({b:read(source,b) for b in ("cpu","metal")})
    history={t.name.removeprefix("spec_").removeprefix("alt_") for t in previous.ALL+exp.CASES}
    args={x for t in previous.ALL if isinstance(t,exp.Expression) for x in (t.left,t.right)}
    if (len(BY_NAME)!=len(ALL) or len({t.prompt for t in ALL})!=len(ALL)
            or any(t.name.removeprefix("spec_") in history for t in FRESH)
            or any(x in args for t in BANKS["transfer"] for x in (t.left,t.right))):
        raise ValueError("overlap")
    return dict(source=source.name,broad=broad.name,model=read(source,"protocol")["model"],
        rejected=read(source,"fit")["adapter_id"],evidence=evidence,replay=old.REPLAY+sorted(evidence),
        policy=read(source,"protocol")["policy"],limit=exp.LIMIT,attempts=1,
        groups={k:[t.name for t in v] for k,v in GROUPS.items()},scored=[t.name for t in SCORED],
        controls={k:[t.name for t in v] for k,v in EXTRA.items()},
        tasks=[dict(name=t.name,prompt=t.prompt,target=getattr(t,"target",None)) for t in ALL])


def decisions(rows,scores,witnesses):
    reports={}
    for arm in ("narrow","broad","targeted"):
        outputs={b:dict(base=r["base"],sequence=r[arm]) for b,r in rows.items()}
        reports[arm]=old.judge(outputs,dict(base=scores["base"],sequence=scores[arm]),witnesses,
            cases=BY_NAME,groups=GROUPS,scored=SCORED,extra_controls=EXTRA)
    return reports


def run(source,broad,model,build,out,reverse=False):
    spec=plan(source,broad,model)
    exp.save(out/"protocol.json",spec)
    heads,witnesses,raw=old.train(model,build,out,spec["replay"])
    if (witnesses!=read(source,"witnesses") or
            not (out/"fit.txt").read_bytes().startswith((source/"fit.txt").read_bytes()) or
            any(raw["q8"][n]["line"]!=v["correct"] for n,v in spec["evidence"].items())):
        raise ValueError("training input changed")
    heads={"targeted":heads["sequence"],"narrow":(source/"sequence.slie",spec["rejected"]),
           "broad":(broad/"sequence.slie",read(broad,"fit")["adapter_id"])}
    outputs={}
    for b in (("cpu","metal") if reverse else ("metal","cpu")):
        prior=read(broad,b)
        rows=exp.evaluate(model,b,{"narrow":heads["narrow"],"broad":heads["broad"]},reverse,FRESH)
        with exp.Engine(model,backend=b,concurrency=8 if reverse else 24,queue_limit=32,kv_bytes=96<<20) as engine:
            slot=engine._stage(*heads["targeted"],exp.BASE)
            rows["targeted"]=exp.batch(engine,slot,ALL[::-1] if reverse else ALL)
        for k,v in prior.items():
            rows[k].update(v)
        if b=="cpu" and any(rows["base"][n]!=v for n,v in raw["q8"].items()):
            raise ValueError("baseline mismatch")
        outputs[b]=rows
        exp.save(out/(b+".json"),rows)
        print(b,"done",flush=True)
    scores=exp.score(model,build,heads,SCORED)
    for k,v in read(broad,"scores").items():
        if any(scores[k][n]!=s for n,s in v.items()):
            raise ValueError("score mismatch")
    exp.save(out/"scores.json",scores)
    results=decisions(outputs,scores,witnesses)
    exp.save(out/"results.json",results)
    print({k:r["failures"] for k,r in results.items()},flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source",type=Path)
    parser.add_argument("broad",type=Path)
    parser.add_argument("--model",type=Path,default=Path("models/qwen.gguf"))
    parser.add_argument("--build",type=Path,default=Path("build"))
    parser.add_argument("--audit",type=Path)
    args=parser.parse_args()
    previous.audit.audit(args.source)
    if args.audit:
        with tempfile.TemporaryDirectory() as tmp:
            out=Path(tmp)
            run(args.source,args.broad,args.model,args.build,out,True)
            for path in out.iterdir():
                saved=args.audit/path.name
                if path.read_bytes()!=saved.read_bytes() and (path.suffix!=".json" or json.loads(path.read_text())!=json.loads(saved.read_text())):
                    raise ValueError("replay mismatch "+path.name)
            print("all files matched")
    else:
        out=Path(tempfile.mkdtemp(dir="runs",prefix="targeted-"))
        print(out,flush=True)
        run(args.source,args.broad,args.model,args.build,out)
