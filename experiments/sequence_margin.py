"""Offline dual-precision sequence repair with per-answer semantic retention."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import statistics
import subprocess
import sys
import tempfile
import time

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from experiments import contract_transfer as prev
from experiments.mask_semantics import classify,retention

exp=prev.exp
BANKS={
 "primary":exp.tasks("before_bits","after_bits",
    "sensor_state_delta packet_changes_mask changed_bus_flags pixel_toggle_mask "
    "interrupt_flags_changed toggled_pin_bits flipped_selector_bits clock_bit_difference",
    "common_bus_flags packet_bits_in_both active_sensor_intersection common_pin_flags",
    "union_bus_flags combined_packet_bits all_sensor_states merged_pin_flags"),
 "transfer":exp.tasks("old_flags","new_flags",
    "modified_disk_flags task_switch_bits changed_signal_bits altered_socket_flags "
    "toggled_route_bits cache_state_changes flag_changes_in_page differing_file_flags",
    "shared_disk_flags task_bits_in_both signal_flag_intersection common_socket_bits",
    "all_disk_flags merge_task_flags combined_signal_bits socket_flag_union")}
GROUPS={}
for label,bank in BANKS.items():
    for suffix,cases in (("",bank[:8]),("_controls",bank[8:])):
        GROUPS[label+suffix]=[prev.Contract("spec_"+t.name,t.left,t.right,t.target) for t in cases]
FRESH=sum(GROUPS.values(),[])
OLD=prev.ALL+prev.prior.ALL
ALL=FRESH+OLD
REPLAY=["spec_shared_port_flags","spec_common_sensor_bits","spec_merge_sensor_flags",
        "spec_union_device_bits","spec_shared_channel_flags","spec_relay_bits_in_both"]
BY_NAME={t.name:t for t in ALL}
TRAIN=[t for label in ("primary","transfer") for t in prev.GROUPS[label]]
SCORED=FRESH+[t for label in ("primary_controls","transfer_controls") for t in prev.GROUPS[label]]


def protocol(model):
    history={t.name.removeprefix("spec_").removeprefix("alt_") for t in OLD+exp.CASES}
    args={x for t in OLD if isinstance(t,exp.Expression) for x in (t.left,t.right)}
    if (len(BY_NAME)!=len(ALL) or len({t.prompt for t in ALL})!=len(ALL)
            or any(t.name.removeprefix("spec_") in history for t in FRESH)
            or any(x in args for t in BANKS["transfer"] for x in (t.left,t.right))):
        raise ValueError("fixture leak")
    return dict(model=exp.protocol(model)["model"],replay=REPLAY,
                training=[t.name for t in TRAIN],selection="first four witnessed failures per bank in both CPU modes",
                fit="dual sequence margin including newline",limit=exp.LIMIT,
                policy=dict(min_repaired_per_bank=1,min_fresh_wins_per_bank=1,max_losses=0,
                            min_fresh_mean_nll_gain=.01,max_control_mean_nll_increase=.02),
                fresh={k:[t.name for t in v] for k,v in GROUPS.items()},
                scored=[t.name for t in SCORED],
                tasks=[dict(name=t.name,prompt=t.prompt,target=getattr(t,"target",None)) for t in ALL])


def select(raw):
    result={}
    for group in ("primary","transfer"):
        chosen={}
        for t in prev.GROUPS[group]:
            witness={k:classify(t,raw[k][t.name]) for k in ("q8","float")}
            if all(v["status"]=="wrong" for v in witness.values()):
                chosen[t.name]=witness
            if len(chosen)==4:
                break
        if len(chosen)!=4:
            raise ValueError("insufficient witnessed repairs")
        result[group]=chosen
    return result


def train(model,build,out,replay=REPLAY):
    raw=exp.reproduce(model,TRAIN+[BY_NAME[n] for n in replay])
    exp.save(out/"training.json",raw)
    selected=select(raw)
    return fit_examples(model,build,out,replay,selected,raw,BY_NAME)


def fit_examples(model,build,out,replay,selected,raw,cases):
    exp.save(out/"witnesses.json",selected)
    ids=[]
    for n in [n for bank in selected.values() for n in bank]+replay:
        t=cases[n]
        line=raw["q8"][n]["line"] if n in replay else exp.answer(t)
        if classify(t,dict(line=line,ended=True))["status"]!="correct" or (n in replay and not raw["q8"][n]["ended"]):
            raise ValueError("invalid target")
        prefix=exp.encode(build,model,t.prompt)
        full=exp.encode(build,model,t.prompt+line+"\n")
        if full[:len(prefix)]!=prefix or not 1<len(full)-len(prefix)<=exp.LIMIT:
            raise ValueError("target tokenization")
        ids.append([len(prefix),*full])
    payload=exp.lines(ids).encode()
    (out/"fit.txt").write_bytes(payload)
    path=out/"sequence.slie"
    start=time.monotonic()
    output=subprocess.check_output([build/"slie-fit",model,path,"--sequence-margin","--dual-precision",
                                    "--protect-last",str(len(replay))],input=payload,timeout=300)
    stats=dict(line.split("\t") for line in output.decode().splitlines())
    exp.save(out/"fit.json",stats)
    print("fit seconds",time.monotonic()-start,stats,flush=True)
    artifact=path.read_bytes()
    recipe=f"project-v1/{len(replay)}/dual-q8-float-v1/positive-v1/sequence-margin-v1/gap0.25/guard1/sweeps1024\n"
    key=hashlib.sha256(recipe.encode()+payload).hexdigest()
    if stats.get("active_qr")=="1":
        key=hashlib.sha256(("active-qr-v1/"+key).encode()).hexdigest()
    count=lambda rows:2*sum(len(r)-1-r[0] for r in rows)
    if (artifact[:8]!=b"SLIEPOS2" or artifact[56:88].hex()!=key or artifact[88:120]!=bytes(32)
            or hashlib.sha256(artifact[:-32]).digest()!=artifact[-32:] or artifact[-32:].hex()!=stats["adapter_id"]
            or int(stats["targets"])!=count(ids[:-len(replay)])
            or int(stats["guarded_targets"])!=count(ids[-len(replay):])
            or float(stats["max_protected_logit_drift"])!=0 or not .99999<=float(stats["min_guard_margin"])<math.inf):
        raise ValueError("invalid fit")
    return {"sequence":(path,stats["adapter_id"])},selected,raw


def judge(outputs,scores,selected,*,cases=BY_NAME,groups=GROUPS,scored=SCORED,extra_controls=None):
    if set(outputs)!={"cpu","metal"} or set(scores)!={"base","sequence"}:
        raise ValueError("missing comparison")
    if set(selected)!={"primary","transfer"}:
        raise ValueError("missing repair bank")
    for label,bank in selected.items():
        if len(bank)!=4 or not set(bank)<={t.name for t in prev.GROUPS[label]}:
            raise ValueError("unmatched repair bank")
        for n,w in bank.items():
            if (set(w)!={"q8","float"} or any(v["status"]!="wrong" for v in w.values())
                    or w["q8"]!=classify(cases[n],outputs["cpu"]["base"][n])):
                raise ValueError("unverified repair")
    failures=[]
    summary={}
    for b in ("metal","cpu"):
        versions=outputs[b]
        if set(versions)!={"base","sequence"}:
            raise ValueError("version coverage")
        semantic={}
        for k,rows in versions.items():
            if set(rows)!=set(cases):
                raise ValueError("missing generation")
            semantic[k]={}
            for n,row in rows.items():
                t=cases[n]
                if (type(row["ended"]) is not bool or type(row["tokens"]) is not int or not 1<=row["tokens"]<=exp.LIMIT
                        or row["ok"] is not (row["ended"] and exp.check_line(t,row["line"]))):
                    raise ValueError("invalid generation")
                semantic[k][n]=classify(t,row) if isinstance(t,exp.Expression) else dict(status="correct" if row["ok"] else "unverified")
        change=retention(semantic["base"],semantic["sequence"])
        if not change["retained"]:
            failures.append(b+" lost answers")
        banks={}
        for g,tasks in groups.items():
            good=lambda k:sorted(t.name for t in tasks if semantic[k][t.name]["status"]=="correct")
            wins=sorted(set(good("sequence"))-set(good("base")))
            banks[g]=dict(base=len(good("base")),sequence=len(good("sequence")),wins=wins)
            if g in ("primary","transfer"):
                if not wins:
                    failures.append(b+" "+g+" no fresh wins")
                repairs=sorted(n for n in selected[g] if n in change["wins"] and semantic["base"][n]["status"]=="wrong")
                banks[g]["repairs"]=repairs
                if not repairs:
                    failures.append(b+" "+g+" no repairs")
        summary[b]=dict(change=change,banks=banks)
    if any(set(r)!={t.name for t in scored} or any(not 0<=v<math.inf for v in r.values()) for r in scores.values()):
        raise ValueError("score coverage")
    gains={}
    for g,tasks in {**groups,**(extra_controls or {}),**{"old_"+k:v for k,v in prev.GROUPS.items() if k in ("primary_controls","transfer_controls")}}.items():
        gains[g]=statistics.fmean(scores["base"][t.name]-scores["sequence"][t.name] for t in tasks)
        if gains[g]<(-.02 if g.endswith("controls") else .01):
            failures.append(g+" likelihood")
    return dict(summary=summary,gains=gains,failures=failures,passed=not failures)


def run(model,build,out,reverse):
    exp.save(out/"protocol.json",protocol(model))
    heads,selected,raw=train(model,build,out)
    outputs={}
    for b in (("cpu","metal") if reverse else ("metal","cpu")):
        rows=outputs[b]=exp.evaluate(model,b,heads,reverse,ALL)
        if b=="cpu" and any(rows["base"][n]!=row for n,row in raw["q8"].items()):
            raise ValueError("base changed")
        exp.save(out/(b+".json"),rows)
        print(b,"done",flush=True)
    scores=exp.score(model,build,heads,SCORED)
    exp.save(out/"scores.json",scores)
    result=judge(outputs,scores,selected)
    exp.save(out/"results.json",result)
    print(result["failures"],flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model",type=Path,default=Path("models/qwen.gguf"))
    parser.add_argument("--build",type=Path,default=Path("build"))
    parser.add_argument("--audit",type=Path)
    args=parser.parse_args()
    if args.audit:
        with tempfile.TemporaryDirectory() as tmp:
            out=Path(tmp)
            run(args.model,args.build,out,True)
            for p in out.iterdir():
                old=args.audit/p.name
                if p.read_bytes()!=old.read_bytes() and (p.suffix!=".json" or json.loads(p.read_text())!=json.loads(old.read_text())):
                    raise ValueError("replay mismatch "+p.name)
            print("all files matched")
    else:
        Path("runs").mkdir(exist_ok=True)
        out=Path(tempfile.mkdtemp(dir="runs",prefix="sequence-"))
        print(out,flush=True)
        run(args.model,args.build,out,False)
