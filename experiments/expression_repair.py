"""Repair reproducibly wrong binary expressions and evaluate whole lines offline."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import re
import statistics
import subprocess
import sys
import tempfile
import time

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from experiments.operator_guard import (CASES, TASKS, LINES, CONTROLS, Expression, check_line, JOBS,
                                        Engine, BASE, LIMIT, generate, save)
from experiments.operator_trial import ORACLES, OPERATORS
from experiments.audit_alignment import check_scores, lines


def tasks(left, right, xor="", both="", either=""):
    return [Expression(name,left,right,op) for names,op in [(xor,"^"),(both,"&"),(either,"|")]
            for name in names.split()]


GROUPS = {
    "train":tasks("left_mask","right_mask",
        "changed_flags_only toggled_bitmask locate_flipped_bits bitwise_change_map differing_flags "
        "mask_xor_result detect_toggled_bits exclusive_bit_positions compare_flag_changes "
        "bits_that_flipped mask_transition_bits differing_mask_bits"),
    "replay":tasks("left_mask","right_mask",both=
        "shared_mask_bits flags_in_both_masks intersect_flag_masks common_access_bits "
        "bitwise_mask_intersection overlapping_permissions and_flag_masks matching_set_bits_only",
        either="or_flag_masks combine_permission_bits all_enabled_flags either_mask_set "
        "mask_union_bits inclusive_mask_union flags_in_either_mask bitwise_union_of_masks"),
    "primary":tasks("left_mask","right_mask",
        "bits_flipped_between_masks changed_access_flags toggled_bit_positions only_one_mask_set "
        "mask_change_indicator exclusive_bit_union_mask differing_switches compute_changed_mask"),
    "primary_controls":tasks("left_mask","right_mask",both=
        "common_enabled_flags flags_shared_by_masks mask_pair_intersection simultaneous_bits "
        "bits_enabled_in_both common_mask_only",
        either="merged_flag_bits either_enabled_mask flags_from_both_masks inclusive_mask_or "
        "all_enabled_bits union_mask_pair"),
    "transfer":tasks("first_mask","second_mask",
        "flips_between_states bit_mask_difference changed_flag_positions bitwise_exclusive_union "
        "switches_that_changed detect_bit_changes mismatching_flags toggled_permissions_mask"),
    "transfer_controls":tasks("first_mask","second_mask",both=
        "intersection_of_masks flags_set_in_both overlapping_mask_flags common_bits_mask "
        "both_enabled_mask intersect_enabled_bits",
        either="combined_bit_set bitwise_or_pair mask_combination union_of_enabled_bits "
        "either_mask_bits collect_enabled_flags"),
    "previous_xor":LINES[:8], "previous_controls":LINES[8:], "general":CONTROLS
}
ALL = sum(GROUPS.values(),[])
EXPRESSIONS = [t for t in ALL if isinstance(t,Expression)]
POLICY = dict(min_reproduced=2, min_repaired=1, min_wins_per_new_group=1, max_losses=0,
              min_nll_gain=.01,max_control_nll_increase=.02)


def answer(t):
    return f" {t.left} {t.target} {t.right}"


def protocol(model):
    names=[t.name for t in ALL+CASES]
    prompts=[t.prompt for t in ALL]+[t.prefix for t in CASES]
    if len(names)!=len(set(names)) or len(prompts)!=len(set(prompts)):
        raise ValueError("fixture overlap")
    for t in EXPRESSIONS:
        if not check_line(t,answer(t)):
            raise ValueError("invalid reference")
    with model.open("rb") as stream:
        fingerprint=hashlib.file_digest(stream,"sha256").hexdigest()
    return dict(model=fingerprint,policy=POLICY,limit=LIMIT,conditions=JOBS,
                train="same completed wrong operator twice per CPU mode, witnessed and corrected",
                fixed="replay plus training lines correct under both CPU modes",
                scoring="greedy first line on CPU Q8 and Metal, CPU Q8 mean NLL including newline",
                groups={k:[dict(name=t.name,prompt=t.prompt,oracle=t.target if isinstance(t,Expression) else t.kind)
                           for t in group] for k,group in GROUPS.items()})


def witness(t,row):
    # Only credit a repair when exactly one token substitution fixes the full line.
    if not row["ended"] or row["ok"]:
        return None
    match=re.fullmatch(r" "+re.escape(t.left)+r" ([&|^]) "+re.escape(t.right),row["line"])
    if not match or match[1]==t.target or not check_line(t,answer(t)):
        return None
    for x in range(16):
        for y in range(16):
            got=OPERATORS[match[1]](x,y)
            expected=ORACLES[t.target](x,y)
            if got!=expected:
                return dict(x=x,y=y,got=got,expected=expected)
    return None


def batch(engine,slot,group):
    results={}
    for start in range(0,len(group),24):
        results.update(generate(engine,slot,group[start:start+24],check_line))
        if any(engine.stats()[k] for k in ("queued","active","reserved","resident")):
            raise RuntimeError("leaked KV or request")
    return results


def reproduce(model,train=GROUPS["train"]):
    outputs={}
    for name,q8 in [("q8",True),("float",False)]:
        with Engine(model,q8=q8,concurrency=24,kv_bytes=96<<20) as engine:
            original=batch(engine,0,train)
            if batch(engine,0,train[::-1])!=original:
                raise ValueError("unstable training output")
            outputs[name]=original
    return outputs


def selection(outputs):
    failures,anchors={},list(GROUPS["replay"])
    for t in GROUPS["train"]:
        a,b=(outputs[k][t.name] for k in ("q8","float"))
        if a["ok"] and b["ok"]:
            anchors.append(t)
        elif a==b and (counterexample:=witness(t,a)):
            failures[t.name]=counterexample
    if len(failures)<POLICY["min_reproduced"]:
        raise ValueError("too few witnessed failures")
    return failures,anchors


def encode(build,model,text):
    return list(map(int,subprocess.check_output([build/"slie","tokenize",model,text],timeout=60).split()))


def payload(build,model,observations,failures,anchors,train=GROUPS["train"]):
    data=[]
    for t in [t for t in train if t.name in failures]+anchors:
        prefix=encode(build,model,t.prefix)
        target=encode(build,model,t.prefix+" "+t.target)
        corrected=encode(build,model,t.prompt+answer(t))
        if target[:-1]!=prefix or corrected[:len(target)]!=target:
            raise ValueError("unstable operator boundary")
        if t.name in failures:
            generated=encode(build,model,t.prompt+observations["q8"][t.name]["line"])
            i=len(prefix)
            if generated[:i]!=prefix or generated[i]==corrected[i] or generated[i+1:]!=corrected[i+1:]:
                raise ValueError("not a single-token repair")
        data.append([len(prefix),*target])
    return lines(data).encode()


def fit(out,build,model):
    observations=reproduce(model)
    save(out/"training-lines.json",observations)
    failed,anchors=selection(observations)
    save(out/"witnesses.json",failed)
    print("witnesses",len(failed),"anchors",len(anchors),flush=True)
    data=payload(build,model,observations,failed,anchors)
    (out/"input.txt").write_bytes(data)
    heads={}
    for k,flags in JOBS.items():
        path=out/(k+".slie")
        start=time.monotonic()
        raw=subprocess.check_output([build/"slie-fit",model,path,"--positive-margin","--dual-precision",
                                     "--protect-last",str(len(anchors)),*flags],input=data,timeout=300)
        info=dict(line.split("\t") for line in raw.decode().splitlines())
        info["seconds"]=time.monotonic()-start
        if (int(info["targets"])!=2*len(failed) or int(info["protected_targets"])!=2*len(anchors)
                or not 0<=float(info["max_protected_logit_drift"])<=1e-5
                or info["parent_id"]!=BASE or (flags and (int(info["guarded_targets"])!=2*len(GROUPS["replay"])
                or not .99999<=float(info["min_guard_margin"])<math.inf))):
            raise ValueError("wrong fit constraints")
        save(out/(k+"-fit.json"),info)
        heads[k]=(path,info["adapter_id"])
    return heads,observations,failed


def score(model,build,heads,expressions=EXPRESSIONS):
    ids=[]
    for t in expressions:
        prefix=encode(build,model,t.prompt)
        full=encode(build,model,t.prompt+answer(t)+"\n")
        if full[:len(prefix)]!=prefix or not 1<len(full)-len(prefix)<=LIMIT:
            raise ValueError("reference token mismatch")
        ids.append([len(prefix),*full])
    table=subprocess.check_output([build/"slie","compare-sequences",model,*[path for path,_ in heads.values()]],
                                  input=lines(ids),text=True,timeout=600)
    values=check_scores(table,ids,{"base":"base",**{k:digest for k,(_,digest) in heads.items()}})
    return {k:{t.name:v for t,v in zip(expressions,row,strict=True)} for k,row in values.items()}


def evaluate(model,backend,heads,reverse=False,fixtures=ALL):
    with Engine(model,backend=backend,concurrency=8 if reverse else 24,queue_limit=32,kv_bytes=96<<20) as engine:
        versions={"base":0,**{k:engine._stage(path,digest,BASE) for k,(path,digest) in heads.items()}}
        return {k:batch(engine,versions[k],fixtures[::-1] if reverse else fixtures)
                for k in (list(versions)[::-1] if reverse else versions)}


def decide(outputs,scores,failed,*,groups=GROUPS,jobs=JOBS,repairs=None):
    fixtures=sum(groups.values(),[])
    if (not jobs or "base" in jobs or not {"train","primary","transfer"}<=set(groups)
            or not all(groups.values()) or len({t.name for t in fixtures})!=len(fixtures)):
        raise ValueError("invalid evaluation groups")
    if repairs is None:
        repairs={k:("train",failed) for k in jobs}
    if set(repairs)!=set(jobs):
        raise ValueError("missing repair conditions")
    for label,witnessed in repairs.values():
        if (label not in groups or not witnessed or len(witnessed)<POLICY["min_reproduced"]
                or not set(witnessed)<={t.name for t in groups[label]}):
            raise ValueError("invalid repair witnesses")
    report={}
    for backend,versions in outputs.items():
        if set(versions)!={"base",*jobs}:
            raise ValueError("incomplete comparison")
        for rows in versions.values():
            if set(rows)!={t.name for t in fixtures}:
                raise ValueError("incomplete cases")
            for t in fixtures:
                r=rows[t.name]
                if (type(r["ended"]) is not bool or type(r["tokens"]) is not int or not 1<=r["tokens"]<=LIMIT
                        or not isinstance(r["line"],str) or r["ok"] is not (r["ended"] and check_line(t,r["line"]))):
                    raise ValueError("invalid verdict")
        report[backend]={}
        for k in jobs:
            summary,reasons={},[]
            for label,group in groups.items():
                def good(key):
                    return {t.name for t in group if versions[key][t.name]["ok"]}
                a,b=good("base"),good(k)
                summary[label]=dict(base=len(a),candidate=len(b),wins=sorted(b-a),losses=sorted(a-b))
                if len(a-b)>POLICY["max_losses"]:
                    reasons.append(label+" lost answers")
                repair_group,witnessed=repairs[k]
                if label==repair_group and len((b-a)&set(witnessed))<POLICY["min_repaired"]:
                    reasons.append("no witnessed repair")
                target=label in ("primary","transfer")
                if target and len(b-a)<POLICY["min_wins_per_new_group"]:
                    reasons.append(label+" insufficient wins")
                if backend=="cpu" and label!="general":
                    if any(not 0<=scores[key][t.name]<math.inf for key in ("base",k) for t in group):
                        raise ValueError("invalid NLL")
                    gain=statistics.fmean(scores["base"][t.name]-scores[k][t.name] for t in group)
                    summary[label]["mean_nll_gain"]=gain
                    if target and gain<POLICY["min_nll_gain"]:
                        reasons.append(label+" insufficient likelihood gain")
                    if label.endswith("controls") and gain < -POLICY["max_control_nll_increase"]:
                        reasons.append(label+" likelihood regression")
            report[backend][k]=dict(summary=summary,failures=reasons)
    return dict(backends=report,passed={k:set(outputs)=={"cpu","metal"} and
                all(not v[k]["failures"] for v in report.values()) for k in jobs})


def run(out,model,build,metal):
    save(out/"protocol.json",protocol(model))
    heads,initial,failed=fit(out,build,model)
    outputs={}
    for backend in (["metal","cpu"] if metal else ["cpu"]):
        rows=outputs[backend]=evaluate(model,backend,heads)
        if backend=="cpu" and any(rows["base"][k]!=v for k,v in initial["q8"].items()):
            raise ValueError("training baseline changed")
        save(out/(backend+".json"),rows)
        print(backend,"generation complete",flush=True)
    scores=score(model,build,heads)
    save(out/"scores.json",scores)
    results=decide(outputs,scores,failed)
    save(out/"results.json",results)
    print(results["passed"],flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model",type=Path,default=Path("models/qwen.gguf"))
    parser.add_argument("--build",type=Path,default=Path("build"))
    parser.add_argument("--metal",action="store_true")
    args=parser.parse_args()
    Path("runs").mkdir(exist_ok=True)
    out=Path(tempfile.mkdtemp(prefix="expression-",dir="runs"))
    print(out,flush=True)
    run(out,args.model,args.build,args.metal)
