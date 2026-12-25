"""Matched witnessed repairs with fixed versus varied argument names."""
import argparse
from dataclasses import dataclass
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import time

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from experiments import expression_repair as exp
from experiments.audit_expression import check_recipe

PAIRS=[("first_mask","second_mask"),("source_mask","target_mask"),("prior_mask","next_mask")]
NAMES="""changed_flags_only locate_flipped_bits detect_toggled_bits mask_transition_bits
changed_permission_bits flags_toggled_between bitmask_changes_only transitions_in_flags
mask_flip_positions flags_that_flipped mark_changed_bits flag_transition_positions
differing_bit_positions mask_change_bits flipped_state_flags toggle_bit_locations
check_bit_changes different_mask_flags mark_toggled_flags flipped_permission_mask
flag_state_changes compute_bit_flips pinpoint_changed_flags changed_status_bits""".split()


@dataclass(frozen=True)
class Alternate(exp.Expression):
    @property
    def prompt(self):
        return f"def {self.name.removeprefix('alt_')}({self.left}, {self.right}):\n    return"

    @property
    def prefix(self):
        return self.prompt+" "+self.left


FIXED=exp.tasks("left_mask","right_mask"," ".join(NAMES))
VARIED=[Alternate("alt_"+name,*PAIRS[i%3],"^") for i,name in enumerate(NAMES)]
ANCHORS=exp.GROUPS["replay"]+sum([
    exp.tasks(*pair,both=f"common_permission_flags_{i} mask_intersection_result_{i}",
              either=f"all_active_flags_{i} combined_mask_union_{i}")
    for i,pair in enumerate(PAIRS)],[])
GROUPS={
    "train":FIXED,"alternate":VARIED,"replay":ANCHORS,
    "primary":exp.tasks("left_mask","right_mask",
        "positions_toggled_between_inputs mask_flips_only differing_access_bits flags_changed_between_masks "
        "difference_in_flag_bits pairwise_xor_bits modified_mask_positions switch_transition_flags"),
    "primary_controls":exp.tasks("left_mask","right_mask",both=
        "flags_active_in_both bitwise_common_flags common_switch_bits shared_bits_between_masks "
        "flags_intersection_result enabled_by_both",
        either="all_active_mask_bits merge_switch_flags either_flag_enabled combine_two_bitsets "
        "flags_present_in_either union_of_flag_bits"),
    "transfer":exp.tasks("initial_mask","final_mask",
        "altered_bit_positions compare_toggled_flags permissions_that_changed find_flip_mask "
        "bits_modified_between flag_difference_mask mask_xor_bits differing_state_bits"),
    "transfer_controls":exp.tasks("initial_mask","final_mask",both=
        "enabled_in_both_masks flag_intersection_bits common_permission_mask concurrent_bits "
        "shared_flag_positions masks_in_common",
        either="joined_mask_bits bitwise_union_flags either_permission_enabled all_flags_combined "
        "combined_mask_bits merge_enabled_flags"),
    **{"old_"+k:v for k,v in exp.GROUPS.items() if k not in ("train","replay","general")},
    "general":exp.GROUPS["general"],
}
ALL=sum(GROUPS.values(),[])
EXPRESSIONS=[t for t in ALL if isinstance(t,exp.Expression)]
ARMS={"fixed":"train","varied":"alternate"}


def protocol(model):
    history={t.name for t in exp.ALL+exp.CASES}
    names=[t.name for t in ALL]
    if (len(names)!=len(set(names)) or len({t.prompt for t in ALL})!=len(ALL)
            or len(NAMES)!=len(set(NAMES)) or any(t.name in history for k in
            ("primary","primary_controls","transfer","transfer_controls") for t in GROUPS[k])):
        raise ValueError("fixture overlap")
    if any(not exp.check_line(t,exp.answer(t)) for t in EXPRESSIONS):
        raise ValueError("invalid oracle")
    return dict(model=exp.protocol(model)["model"],policy=exp.POLICY,limit=exp.LIMIT,arms=ARMS,
                selection="same witnessed wrong operator across both names and CPU modes, twice",
                minimum_pairs=2,fit="positive dual precision guarded replay with identical anchors",
                groups={k:[dict(name=t.name,prompt=t.prompt,oracle=getattr(t,"target",None))
                           for t in group] for k,group in GROUPS.items()})


def matched(raw):
    selected={k:{} for k in ARMS}
    pairs=set()
    for a,b in zip(FIXED,VARIED,strict=True):
        def stable(t):
            row=raw["q8"][t.name]
            if row==raw["float"][t.name]:
                return exp.witness(t,row)
        x,y=stable(a),stable(b)
        if x and x==y and raw["q8"][a.name]["line"].split()[1]==raw["q8"][b.name]["line"].split()[1]:
            selected["fixed"][a.name]=x
            selected["varied"][b.name]=y
            pairs.add((b.left,b.right))
    if len(pairs)<2 or len(selected["fixed"])<exp.POLICY["min_reproduced"]:
        raise ValueError("too few distinct matched repairs")
    return selected


def train(out,model,build):
    raw=exp.reproduce(model,FIXED+VARIED)
    exp.save(out/"training-lines.json",raw)
    selected=matched(raw)
    exp.save(out/"witnesses.json",selected)
    print("matched",list(selected["fixed"]),flush=True)
    heads={}
    for key,group in ARMS.items():
        data=exp.payload(build,model,raw,selected[key],ANCHORS,GROUPS[group])
        (out/(key+".txt")).write_bytes(data)
        path=out/(key+".slie")
        start=time.monotonic()
        result=subprocess.check_output([build/"slie-fit",model,path,"--positive-margin","--dual-precision",
                                        "--protect-last",str(len(ANCHORS)),"--guard-replay"],input=data,timeout=300)
        stats=dict(line.split("\t") for line in result.decode().splitlines())
        check_recipe(path.read_bytes(),stats,json.loads((out/"protocol.json").read_text())["model"],
                     data,len(ANCHORS),True)
        if (int(stats["targets"])!=2*len(selected[key]) or int(stats["guarded_targets"])!=2*len(ANCHORS)
                or int(stats["protected_targets"])!=2*len(ANCHORS)
                or not 0<=float(stats["max_protected_logit_drift"])<=1e-5
                or not .99999<=float(stats["min_guard_margin"])<float("inf")):
            raise ValueError("invalid replay protection")
        exp.save(out/(key+"-fit.json"),stats)
        heads[key]=(path,stats["adapter_id"])
        print(key,"fit",time.monotonic()-start,flush=True)
    return heads,raw,selected


def run(out,model,build,reverse=False):
    exp.save(out/"protocol.json",protocol(model))
    heads,raw,selected=train(out,model,build)
    outputs={}
    for backend in (("cpu","metal") if reverse else ("metal","cpu")):
        rows=outputs[backend]=exp.evaluate(model,backend,heads,reverse,ALL)
        if backend=="cpu" and any(rows["base"][k]!=v for k,v in raw["q8"].items()):
            raise ValueError("training baseline mismatch")
        exp.save(out/(backend+".json"),rows)
        print(backend,"generation complete",flush=True)
    scores=exp.score(model,build,heads,EXPRESSIONS)
    exp.save(out/"scores.json",scores)
    result=exp.decide(outputs,scores,None,groups=GROUPS,jobs=ARMS,
                      repairs={k:(v,selected[k]) for k,v in ARMS.items()})
    exp.save(out/"results.json",result)
    print(result["passed"],flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model",type=Path,default=Path("models/qwen.gguf"))
    parser.add_argument("--build",type=Path,default=Path("build"))
    parser.add_argument("--audit",type=Path)
    args=parser.parse_args()
    if args.audit:
        with tempfile.TemporaryDirectory() as tmp:
            out=Path(tmp)
            run(out,args.model,args.build,True)
            for file in out.iterdir():
                if file.read_bytes()!=(args.audit/file.name).read_bytes():
                    if file.suffix!=".json" or json.loads(file.read_text())!=json.loads((args.audit/file.name).read_text()):
                        raise ValueError("replay mismatch "+file.name)
            print("refits, witnesses, lines, scores and decisions matched")
    else:
        Path("runs").mkdir(exist_ok=True)
        out=Path(tempfile.mkdtemp(dir="runs",prefix="diverse-"))
        print(out,flush=True)
        run(out,args.model,args.build)
