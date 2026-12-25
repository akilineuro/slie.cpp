"""Offline paired replay with a held-out operator bank and full expression checks."""
import argparse
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import re
import subprocess
import sys
import tempfile

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from experiments.operator_positive import (BANKS, TESTS, TRAIN, REPLAY, Case, bank, assess,
                                           evaluate, plan, probes, save, serving, verify)
from experiments.transfer_alignment import BANKS as PRIOR, verify as check_prior
from experiments.run_alignment import Engine, BASE, LIMIT, generate


@dataclass(frozen=True)
class Parenthesized(Case):
    @property
    def prefix(self):
        return f"def {self.name}({self.left}, {self.right}):\n    return ({self.left}"


FRESH = bank(Parenthesized,"before_mask","after_mask",
    ["changed_bit_positions","toggled_permissions","bit_changes_between","updated_switches",
     "mask_exclusive_union","detect_changed_flags","exclusive_set_bits","which_flags_flipped"],
    [("bitwise_and_pair","&"),("permissions_in_common","&"),("shared_set_bits","&"),
     ("both_masks_set","&"),("overlap_flags","&"),("intersection_of_flags","&"),
     ("any_bit_set","|"),("or_masks_pair","|"),("merged_permissions","|"),("union_of_bits","|"),
     ("sum_of_masks","+"),("mask_product","*")])
GROUPS = {**BANKS,"parentheses":FRESH}
CASES = TESTS+FRESH["held_out"]+FRESH["retention"]


@dataclass(frozen=True)
class Expression(Case):
    @property
    def prompt(self):
        return f"def {self.name}({self.left}, {self.right}):\n    return"


LINES = [Expression(name,"left_mask","right_mask",op)
         for op,names in [
            ("^","exclusive_bitwise_or locate_changed_bits toggle_difference mark_flips bits_set_in_only_one flags_modified_between inputs_xor mask_state_changes"),
            ("&","intersect_two_masks keep_common_bits matching_set_flags permissions_shared flags_both_set overlap_mask_bits shared_permissions_mask bitwise_common"),
            ("|","union_two_masks either_flag_set all_mask_bits or_permissions merge_two_masks combine_set_flags inclusive_bit_union bitwise_any")]
         for name in names.split()]
CONTROLS = PRIOR["arithmetic"]+PRIOR["sequences"]
TASKS = LINES+CONTROLS
JOBS = {"projected":[],"guard":["--guard-replay"]}


def check_line(task,text):
    if not isinstance(task,Expression):
        return check_prior(task,text)
    # One commutative binary operation on the two inputs. Never execute a completion.
    if len(text)>128:
        return False
    text=text.strip(" \t")
    if text.startswith("(") and text.endswith(")"):
        text=text[1:-1].strip(" \t")
    match=re.fullmatch(r"([a-z_]+)[ \t]*([&|^])[ \t]*([a-z_]+)",text)
    return bool(match and {match[1],match[3]}=={task.left,task.right} and verify(task,match[2]))


def protocol():
    names = [c.name for c in CASES+TASKS]
    prompts = [c.prefix for c in CASES]+[c.prompt for c in TASKS]
    if len(names)!=len(set(names)) or len(prompts)!=len(set(prompts)):
        raise ValueError("overlap in operator trial")
    return dict(history=plan(),fresh={k:[dict(name=c.name,prefix=c.prefix,target=c.target) for c in FRESH[k]]
                                      for k in ("held_out","retention")},
                lines=[dict(name=t.name,prompt=t.prompt,target=t.target if isinstance(t,Expression) else t.kind)
                       for t in TASKS],limit=LIMIT,jobs=JOBS,guard_gap=1,
                required="all banks pass, no lost lines and a net gain on full XOR expressions on both backends")


def fit(directory,model,build):
    encode,measure = probes(model,build)
    ids = {c:encode(c) for c in TRAIN+REPLAY}
    failed = [c for c in TRAIN if not measure(c,ids[c])["ok"]]
    if len(failed)<2:
        raise ValueError("insufficient failures")
    fixed = REPLAY+[c for c in TRAIN if c not in failed]
    payload = "".join(" ".join(map(str,ids[c]))+"\n" for c in failed+fixed).encode()
    (directory/"input.txt").write_bytes(payload)
    heads,training = {},{}
    for name,extra in JOBS.items():
        path = directory/(name+".slie")
        args = [build/"slie-fit",model,path,"--positive-margin","--dual-precision","--protect-last",str(len(fixed)),*extra]
        out = subprocess.check_output(args,input=payload,timeout=300)
        stats = dict(line.split("\t") for line in out.decode().splitlines())
        raw = path.read_bytes()
        if (raw[:8]!=b"SLIEPOS1" or raw[88:120]!=bytes(32) or hashlib.sha256(raw[:-32]).digest()!=raw[-32:]
                or stats["adapter_id"]!=raw[-32:].hex() or int(stats["targets"])!=2*len(failed)
                or int(stats["protected_targets"])!=2*len(fixed) or not 0<=float(stats["max_protected_logit_drift"])<=1e-5):
            raise ValueError("bad fit")
        if name=="guard" and (int(stats["guarded_targets"])!=2*len(REPLAY)
                              or not .99999<=float(stats["min_guard_margin"])<=1e6):
            raise ValueError("guard not satisfied")
        training[name]=stats
        heads[name]=(path,stats["adapter_id"])
    save(directory/"training.json",training)
    return heads


def line_report(outputs):
    if set(outputs)!={"base",*JOBS}:
        raise ValueError("incomplete conditions")
    for rows in outputs.values():
        if set(rows)!={t.name for t in TASKS}:
            raise ValueError("incomplete line records")
        for t in TASKS:
            r=rows[t.name]
            if (type(r["ended"]) is not bool or type(r["tokens"]) is not int or not 1<=r["tokens"]<=LIMIT
                    or not isinstance(r["line"],str) or r["ok"] is not (r["ended"] and check_line(t,r["line"]))):
                raise ValueError("invalid line record")
    report={}
    for label,tasks in [("xor",LINES[:8]),("and_or",LINES[8:]),("prior",CONTROLS)]:
        def good(key):
            return {t.name for t in tasks if outputs[key][t.name]["ok"]}
        base=good("base")
        report[label]=dict(count=len(tasks),base=len(base))
        for key in JOBS:
            after=good(key)
            report[label][key]=dict(correct=len(after),wins=sorted(after-base),losses=sorted(base-after))
    return report


def lines(directory,model,backend,heads):
    with Engine(model,backend=backend,concurrency=24,queue_limit=32,kv_bytes=96<<20) as engine:
        versions={"base":0,**{k:engine._stage(path,digest,BASE) for k,(path,digest) in heads.items()}}
        outputs={}
        for k,v in versions.items():
            outputs[k]=generate(engine,v,TASKS,check_line)
            if any(engine.stats()[key] for key in ("active","queued","resident","reserved")):
                raise RuntimeError("undrained line batch")
    save(directory/(backend+"-lines.json"),outputs)
    report=line_report(outputs)
    print(backend,report,flush=True)
    return report


def run(directory,model,build,metal):
    save(directory/"protocol.json",protocol())
    heads=fit(directory,model,build)
    backends=["metal","cpu"] if metal else ["cpu"]
    line_results={k:lines(directory,model,k,heads) for k in backends}
    encode,_=probes(model,build)
    data=evaluate(CASES,encode,build,model,{digest:path for path,digest in heads.values()})
    save(directory/"measurements.json",data)
    rows=data["rows"]
    gates={k:assess(rows["base"],rows[digest],GROUPS) for k,(_,digest) in heads.items()}
    save(directory/"gates.json",gates)
    for label,g in gates.items():
        print(label,"passed",sum(not b["failures"] for b in g["banks"].values()),"banks",flush=True)
    for backend in backends:
        predictions=serving(directory,model,backend,heads,cases=CASES)
        if backend=="cpu":
            for key,answers in predictions.items():
                label="base" if key=="base" else heads[key][1]
                if answers!={name:row["prediction"] for name,row in rows[label].items()}:
                    raise ValueError("CPU replay mismatch")
        save(directory/(backend+".json"),predictions)
    passed={key:metal and gates[key]["passed"] and all(
        report["xor"][key]["wins"] and not any(group[key]["losses"] for group in report.values())
        for report in line_results.values()) for key in JOBS}
    save(directory/"results.json",dict(lines=line_results,passed=passed))
    print("offline checks",passed,flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model",type=Path,default=Path("models/qwen.gguf"))
    parser.add_argument("--build",type=Path,default=Path("build"))
    parser.add_argument("--metal",action="store_true")
    args=parser.parse_args()
    Path("runs").mkdir(exist_ok=True)
    directory=Path(tempfile.mkdtemp(prefix="guard-",dir="runs"))
    print(directory,flush=True)
    run(directory,args.model,args.build,args.metal)
