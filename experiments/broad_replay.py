"""Compare frozen six-example replay against broader coverage on the same repairs."""
import argparse
import json
from pathlib import Path
import sys
import tempfile

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from experiments import sequence_margin as old
from experiments import audit_sequence as audit
exp=old.exp
REGRESSIONS={"concurrent_bits","either_mask_bits"}
BANKS={
 "primary":exp.tasks("before_bits","after_bits",
    "changed_timer_bits modified_drive_mask toggled_output_flags updated_pad_bits "
    "gate_bits_flipped detect_counter_changes changed_control_lines bit_changes_in_latch",
    "common_timer_flags shared_drive_bits common_output_mask latch_bits_in_both",
    "merged_timer_flags union_drive_bits combined_output_mask latch_bits_in_either"),
 "transfer":exp.tasks("previous_flags","current_flags",
    "modified_browser_bits changed_menu_flags changed_service_bits toggled_audio_flags "
    "flipped_keyboard_bits driver_flag_changes modified_tab_flags toolbar_bits_changed",
    "common_browser_flags shared_menu_bits service_flags_in_both intersection_of_keyboard_flags",
    "all_browser_flags combined_menu_bits union_service_flags merge_keyboard_flags")}
GROUPS={}
for label,bank in BANKS.items():
    for suffix,cases in (("",bank[:8]),("_controls",bank[8:])):
        GROUPS[label+suffix]=[old.prev.Contract("spec_"+t.name,t.left,t.right,t.target) for t in cases]
FRESH=sum(GROUPS.values(),[])
ALL=FRESH+old.ALL
BY_NAME={t.name:t for t in ALL}
SCORED=FRESH+old.SCORED
EXTRA={"last_"+k:v for k,v in old.GROUPS.items() if k.endswith("controls")}


def read(root,k):
    return json.loads((root/(k+".json")).read_text())


def coverage(base):
    # Only old tasks may enter replay. Omit both known regressions even if eligible.
    pairs={}
    for t in old.ALL:
        if not isinstance(t,exp.Expression) or t.target not in "&|":
            continue
        key=(t.left,t.right,t.target)
        pairs.setdefault(key,None)
        if t.name in REGRESSIONS or t.name in old.REPLAY or pairs[key]:
            continue
        if all(base[b][t.name]["ended"] and base[b][t.name]["line"]==exp.answer(t)
               for b in ("cpu","metal")):
            pairs[key]=t.name
    if len(pairs)!=14 or not all(pairs.values()):
        raise ValueError("incomplete operator coverage")
    return old.REPLAY+[pairs[k] for k in sorted(pairs)]


def protocol(source,model):
    previous=old.protocol(model)
    if read(source,"protocol")!=previous:
        raise ValueError("wrong source trial")
    history={t.name.removeprefix("spec_").removeprefix("alt_") for t in old.ALL+exp.CASES}
    args={x for t in old.ALL if isinstance(t,exp.Expression) for x in (t.left,t.right)}
    if (len(BY_NAME)!=len(ALL) or len({t.prompt for t in ALL})!=len(ALL)
            or any(t.name.removeprefix("spec_") in history for t in FRESH)
            or any(x in args for t in BANKS["transfer"] for x in (t.left,t.right))):
        raise ValueError("fixture overlap")
    replay=coverage({b:read(source,b)["base"] for b in ("cpu","metal")})
    return dict(source=source.name,original=read(source,"fit")["adapter_id"],model=previous["model"],
                replay=replay,excluded=sorted(REGRESSIONS),policy=previous["policy"],
                selection=previous["selection"],training=previous["training"],limit=exp.LIMIT,
                fresh={k:[t.name for t in v] for k,v in GROUPS.items()},
                scored=[t.name for t in SCORED],extra_controls={k:[t.name for t in v] for k,v in EXTRA.items()},
                tasks=[dict(name=t.name,prompt=t.prompt,target=getattr(t,"target",None)) for t in ALL])


def report(outputs,scores,selected):
    result={}
    for arm in ("narrow","broad"):
        rows={b:{"base":r["base"],"sequence":r[arm]} for b,r in outputs.items()}
        result[arm]=old.judge(rows,{"base":scores["base"],"sequence":scores[arm]},selected,
                               cases=BY_NAME,groups=GROUPS,scored=SCORED,extra_controls=EXTRA)
    return result


def run(source,model,build,out,reverse=False):
    spec=protocol(source,model)
    exp.save(out/"protocol.json",spec)
    heads,selected,raw=old.train(model,build,out,spec["replay"])
    original=(source/"fit.txt").read_bytes()
    if not (out/"fit.txt").read_bytes().startswith(original) or selected!=read(source,"witnesses"):
        raise ValueError("changed repair or replay input")
    heads={"broad":heads["sequence"],"narrow":(source/"sequence.slie",spec["original"])}
    outputs={}
    for b in (("cpu","metal") if reverse else ("metal","cpu")):
        prior=read(source,b)
        rows=exp.evaluate(model,b,heads,reverse,FRESH)
        with exp.Engine(model,backend=b,concurrency=8 if reverse else 24,queue_limit=32,kv_bytes=96<<20) as engine:
            slot=engine._stage(*heads["broad"],exp.BASE)
            rows["broad"].update(exp.batch(engine,slot,old.ALL[::-1] if reverse else old.ALL))
        rows["base"].update(prior["base"])
        rows["narrow"].update(prior["sequence"])
        if b=="cpu" and any(rows["base"][n]!=row for n,row in raw["q8"].items()):
            raise ValueError("training baseline changed")
        outputs[b]=rows
        exp.save(out/(b+".json"),rows)
        print(b,"done",flush=True)
    scores=exp.score(model,build,heads,SCORED)
    for label,prior in (("base","base"),("narrow","sequence")):
        if any(scores[label][n]!=v for n,v in read(source,"scores")[prior].items()):
            raise ValueError("score mismatch")
    exp.save(out/"scores.json",scores)
    result=report(outputs,scores,selected)
    exp.save(out/"results.json",result)
    print({k:v["failures"] for k,v in result.items()},flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source",type=Path)
    parser.add_argument("--model",type=Path,default=Path("models/qwen.gguf"))
    parser.add_argument("--build",type=Path,default=Path("build"))
    parser.add_argument("--audit",type=Path)
    args=parser.parse_args()
    audit.audit(args.source)
    if args.audit:
        with tempfile.TemporaryDirectory() as tmp:
            out=Path(tmp)
            run(args.source,args.model,args.build,out,True)
            for path in out.iterdir():
                saved=args.audit/path.name
                if path.read_bytes()!=saved.read_bytes() and (path.suffix!=".json" or json.loads(path.read_text())!=json.loads(saved.read_text())):
                    raise ValueError("replay mismatch "+path.name)
            print("all files matched")
    else:
        out=Path(tempfile.mkdtemp(dir="runs",prefix="broad-"))
        print(out,flush=True)
        run(args.source,args.model,args.build,out)
