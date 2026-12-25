"""Offline signed head calibration with frozen feedback, retention and fresh cases."""
import argparse
import csv
import hashlib
import io
import math
from pathlib import Path
import struct
import subprocess
import sys
import tempfile

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from experiments import retention_feedback as prior
from experiments.explain_feedback import validate

old,exp,read = prior.old,prior.exp,prior.read
HISTORY = prior.HISTORY+prior.FRESH
ARMS = ("base","guarded","gated")


def midpoint(harmful,needed):
    if not harmful or not needed or not all(0<x<math.inf for x in [*harmful,*needed]):
        raise ValueError("invalid activation evidence")
    lo,hi = max(harmful),min(needed)
    value, = struct.unpack("<f",struct.pack("<f",(lo+hi)/2))
    if not lo<value<hi:
        raise ValueError("no separated FP32 threshold")
    return value


def calibrate(signed,feedback,out,model,build):
    names = [n for bank in read(signed,"protocol")["training"].values() for n in bank]
    payload = (feedback/"fit.txt").read_text().splitlines()
    ids = []
    for n,line in zip(names,payload[:len(names)],strict=True):
        data = list(map(int,line.split()))
        if data!=old.encode(build,model,prior.CASES[n],True):
            raise ValueError("training input mismatch")
        ids.append(data[:data[0]+2])
    token, = exp.encode(build,model," (")
    source = feedback/"guarded.slie"
    info = read(feedback,"guarded-fit")
    digest = info["adapter_id"]
    raw = subprocess.check_output([build/"slie","explain-sequences",model,source],
                                  text=True,input=exp.lines(ids),timeout=300)
    rows = list(csv.DictReader(io.StringIO(raw),delimiter="\t"))
    if len(rows)!=2*len(names):
        raise ValueError("calibration coverage")
    def boost(row):
        validate(row,int(info["sequence_rank"]))
        if row["adapter"]!=digest or int(row["predicted"])!=token:
            raise ValueError("wrong activation")
        return sum(map(float,row["predicted_terms"].split(",")))
    ablation = read(feedback,"ablation")
    if ablation["token"]!=token or set(ablation["report"])!=set(old.BACKENDS):
        raise ValueError("ablation mismatch")
    losses = set.union(*(set(r["losses"]) for r in ablation["report"].values()))
    needed = {n:boost(row) for n,row in zip(names,rows[1::2],strict=True) if n in losses}
    failures = {n:boost(v["rows"][2]) for n,v in read(feedback,"explanations").items() if v["status"]=="lost"}
    minimum = midpoint(list(failures.values()),list(needed.values()))
    file = out/"gated.slie"
    stats = dict(line.split("\t") for line in subprocess.check_output(
        [build/"slie","gate-adapter",model,source,file,str(token),str(minimum)],text=True).splitlines())
    blob,base = file.read_bytes(),source.read_bytes()
    if (blob[:8]!=b"SLIEGAT1" or blob[8:56]!=base[8:56] or blob[88:-40]!=base[88:-32]
        or blob[-40:-32]!=struct.pack("<If",token,minimum) or blob[-32:].hex()!=stats["adapter_id"]
        or hashlib.sha256(blob[:-32]).digest()!=blob[-32:] or base[-32:].hex()!=digest):
        raise ValueError("gate artifact mismatch")
    exp.save(out/"calibration.json",dict(needed=needed,failures=failures,minimum=minimum,
                                        token=token,source=digest,**stats))
    print("activation minimum",minimum,flush=True)
    return file,stats["adapter_id"]


def history(out,model,head):
    for b in old.BACKENDS:
        with exp.Engine(model,backend=b,concurrency=24,kv_bytes=96<<20) as engine:
            rows,traces = old.prior.measure(engine,engine._stage(*head,exp.BASE),HISTORY)
        exp.save(out/(b+"-history.json"),rows)
        exp.save(out/(b+"-history-traces.json"),traces)
        print(b,len(rows),"historical generations",flush=True)


BANKS = {
    "original":(old.trial.old.confirm.Paraphrase,exp.tasks("cached_bits","received_bits",
        "changed_broker_flags flipped_printer_bits changed_audio_mask toggled_picker_flags "
        "changed_margin_bits modified_dock_options changed_atlas_flags cursor_bit_changes",
        "common_broker_flags shared_printer_bits overlapping_audio_bits intersect_picker_flags",
        "combined_broker_flags merged_printer_bits union_of_audio_bits combine_picker_flags")),
    "reworded":(old.prior.Reworded,exp.tasks("earlier_bits","later_bits",
        "changed_dial_flags flipped_session_bits changed_shelf_mask toggled_pulse_flags "
        "changed_shader_options modified_overlay_bits changed_viewer_flags rotor_bit_changes",
        "common_dial_flags shared_session_bits intersect_shelf_flags overlapping_rotor_bits",
        "merged_dial_flags combined_session_bits union_of_shelf_flags rotor_bit_union")),
    "unlimited":(prior.Unlimited,exp.tasks("previous_word","next_word",
        "changed_folder_flags flipped_spooler_bits changed_monitor_mask toggled_mirror_flags "
        "changed_input_options modified_ribbon_bits changed_stamp_flags splitter_bit_changes",
        "common_folder_flags shared_spooler_bits intersect_monitor_flags overlapping_splitter_bits",
        "merged_folder_flags combined_spooler_bits union_of_monitor_flags splitter_bit_union"))}
GROUPS = {}
for label,(cls,tasks) in BANKS.items():
    for suffix,subset in (("",tasks[:8]),("_controls",tasks[8:])):
        GROUPS[label+suffix] = [cls(t.name,t.left,t.right,t.target) for t in subset]
FRESH = sum(GROUPS.values(),[])


def manifest(feedback,out,model):
    names = {t.name.split("__")[-1].removeprefix("spec_").removeprefix("alt_") for t in HISTORY}
    args = {x for t in HISTORY if isinstance(t,exp.Expression) for x in (t.left,t.right)}
    if (len(set(t.name for t in HISTORY+FRESH))!=len(HISTORY+FRESH) or
        any(t.name in names or t.left in args or t.right in args for t in FRESH)
        or len(set(t.prompt for t in FRESH))!=len(FRESH)):
        raise ValueError("fixture overlap")
    spec = read(out,"calibration")
    heads = dict(guarded=spec["source"],gated=spec["adapter_id"])
    model_id = exp.protocol(model)["model"]
    for arm,path in (("guarded",feedback),("gated",out)):
        data = (path/(arm+".slie")).read_bytes()
        if data[24:56].hex()!=model_id or data[-32:].hex()!=heads[arm] or hashlib.sha256(data[:-32]).digest()!=data[-32:]:
            raise ValueError("wrong artifact")
    return dict(model=model_id,adapters=heads,policy=prior.POLICY,
                groups={g:[dict(name=t.name,prompt=t.prompt,target=t.target) for t in group]
                        for g,group in GROUPS.items()})


def heads(feedback,out,model):
    spec = manifest(feedback,out,model)
    return {k:((feedback if k=="guarded" else out)/(k+".slie"),v) for k,v in spec["adapters"].items()}


def evaluate(feedback,out,model,build):
    exp.save(out/"protocol.json",manifest(feedback,out,model))
    versions = heads(feedback,out,model)
    for b in old.BACKENDS:
        rows,traces = {},{}
        with exp.Engine(model,backend=b,concurrency=24,kv_bytes=96<<20) as engine:
            for k,slot in {"base":0,**{k:engine._stage(*h,exp.BASE) for k,h in versions.items()}}.items():
                rows[k],traces[k] = old.prior.measure(engine,slot,FRESH)
        exp.save(out/(b+".json"),rows)
        exp.save(out/(b+"-traces.json"),traces)
        print(b,"fresh",flush=True)
    exp.save(out/"scores.json",old.paired_scores(build,model,versions,FRESH))


def judge(signed,confirmation,grouped,feedback,out,model):
    if manifest(feedback,out,model)!=read(out,"protocol"):
        raise ValueError("changed protocol")
    training = {n for v in read(signed,"protocol")["training"].values() for n in v}
    scores = read(out,"scores")
    summary,failures = {},[]
    for b in old.BACKENDS:
        base = {**prior.previous(signed,confirmation,grouped,b),**read(feedback,b)["base"]}
        unfiltered = {**read(feedback,b+"-history"),**read(feedback,b)["guarded"]}
        a = old.correct(base,HISTORY)
        u = old.correct(unfiltered,HISTORY)
        c = old.correct(read(out,b+"-history"),HISTORY,read(out,b+"-history-traces"))
        missed = sorted(training-(c-a))
        if a-c or missed:
            failures.append(b+" retention or training repairs")
        rows,traces = read(out,b),read(out,b+"-traces")
        if set(rows)!=set(ARMS) or set(traces)!=set(ARMS):
            raise ValueError("missing generation")
        good = {k:old.correct(rows[k],FRESH,traces[k]) for k in ARMS}
        groups,issues = prior.compare_fresh(good,scores,GROUPS,arms=ARMS)
        failures.extend(b+" "+issue for issue in issues)
        summary[b] = dict(historical_base=len(a),historical_ungated=len(u),historical_gated=len(c),
            losses=sorted(a-c),recovered=sorted((a-u)&c),lost_ungated_gains=sorted(u-c),
            missed_repairs=missed,groups=groups)
    return dict(summary=summary,failures=failures,passed=not failures)


def verify(signed,confirmation,grouped,feedback,out,model,build):
    with tempfile.TemporaryDirectory() as tmp:
        calibrate(signed,feedback,Path(tmp),model,build)
        for filename in ("gated.slie","calibration.json"):
            if (Path(tmp)/filename).read_bytes()!=(out/filename).read_bytes():
                raise ValueError("reproduction mismatch "+filename)
    versions = heads(feedback,out,model)
    if old.paired_scores(build,model,versions,FRESH)!=read(out,"scores"):
        raise ValueError("score mismatch")
    if judge(signed,confirmation,grouped,feedback,out,model)!=read(out,"results"):
        raise ValueError("decision mismatch")
    names = {n for v in read(signed,"protocol")["training"].values() for n in v}
    names.update(read(out,"calibration")["failures"])
    tasks = [t for t in HISTORY if t.name in names]+FRESH
    for b in old.BACKENDS:
        with exp.Engine(model,backend=b,concurrency=8,queue_limit=32,kv_bytes=96<<20) as engine:
            rows,traces = old.prior.measure(engine,engine._stage(*versions["gated"],exp.BASE),tasks[::-1])
        for suffix,generated in (("",rows),("-traces",traces)):
            expected = {**read(out,b+"-history"+suffix),**read(out,b+suffix)["gated"]}
            if generated!={t.name:expected[t.name] for t in tasks}:
                raise ValueError("reverse replay mismatch "+b+suffix)
        print(b,len(tasks),"reverse replay matched",flush=True)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("signed","confirmation","grouped","feedback"):
        parser.add_argument(name,type=Path)
    parser.add_argument("--model",type=Path,default=Path("models/qwen.gguf"))
    parser.add_argument("--build",type=Path,default=Path("build"))
    parser.add_argument("--audit",type=Path)
    args = parser.parse_args()
    roots = (args.signed,args.confirmation,args.grouped,args.feedback)
    if args.audit:
        verify(*roots,args.audit,args.model,args.build)
    else:
        out = Path(tempfile.mkdtemp(dir="runs",prefix="selective-"))
        print(out,flush=True)
        head = calibrate(args.signed,args.feedback,out,args.model,args.build)
        evaluate(args.feedback,out,args.model,args.build)
        history(out,args.model,head)
        result = judge(*roots,out,args.model)
        exp.save(out/"results.json",result)
        print(result["failures"])
