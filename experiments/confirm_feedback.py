"""Frozen one-shot confirmation under paraphrased contracts and bare controls."""
import argparse
from dataclasses import dataclass
import math
from pathlib import Path
import statistics
import sys
import tempfile

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from experiments import regression_replay as trial
from experiments.audit_sequence import check
from experiments.mask_semantics import classify

exp=trial.exp
CONDITIONS={"^":"the input bits differ","&":"both input bits are one","|":"one or both input bits are one"}


@dataclass(frozen=True)
class Paraphrase(exp.Expression):
    @property
    def prompt(self):
        return (f"def {self.name}({self.left}, {self.right}):\n"
                f'    """Set each output bit to one if {CONDITIONS[self.target]}, otherwise zero. Return the integer."""\n    return')

    @property
    def prefix(self):
        return self.prompt+" "+self.left


BANKS={
 "primary":exp.tasks("before_bits","after_bits",
    "changed_cache_flags detect_register_flips bitmap_change_bits shifted_switch_states "
    "gate_transition_mask altered_frame_flags changed_tunnel_bits flipped_hardware_flags",
    "common_cache_flags intersection_of_registers shared_bitmap_flags overlapping_switch_states",
    "combined_cache_flags union_of_registers merged_bitmap_flags all_switch_states"),
 "transfer":exp.tasks("prior_flags","latest_flags",
    "modified_tag_flags changed_audio_channels flags_flipped_in_session route_change_bits "
    "changed_server_options differing_protocol_flags detect_toggled_modes altered_device_flags",
    "overlapping_tag_flags shared_audio_channels common_session_bits mutual_protocol_flags",
    "combined_tag_flags merged_audio_channels all_session_bits joined_protocol_flags")}
GROUPS={}
for label,bank in BANKS.items():
    for suffix,cases in (("",bank[:8]),("_controls",bank[8:])):
        GROUPS[label+suffix]=[Paraphrase(t.name,t.left,t.right,t.target) for t in cases]
for index,(left,right) in enumerate([("initial_mask","final_mask"),("first_mask","second_mask"),
                                     ("left_mask","right_mask"),("prior_flags","latest_flags")]):
    GROUPS[f"bare_{index}_controls"]=exp.tasks(left,right,
        both=" ".join(f"{prefix}_{index}" for prefix in ("common_tag_bits","shared_active_flags","enabled_by_both_masks","shared_status_flags")),
        either=" ".join(f"{prefix}_{index}" for prefix in ("union_of_tag_bits","merge_active_flags","enabled_by_either_mask","combined_status_flags")))
ALL=sum(GROUPS.values(),[])


def validate():
    names={t.name.removeprefix("spec_").removeprefix("alt_") for t in trial.ALL+exp.CASES}
    old_args={x for t in trial.ALL if isinstance(t,exp.Expression) for x in (t.left,t.right)}
    if (len({t.name for t in ALL})!=len(ALL) or any(t.name in names for t in ALL)
            or any(x in old_args for t in BANKS["transfer"] for x in (t.left,t.right))
            or any(check(t,dict(line=exp.answer(t),ended=True))!="correct" for t in ALL)):
        raise ValueError("confirmation overlap or bad oracle")


def decide(outputs,scores):
    names={t.name for t in ALL}
    if set(outputs)!={"cpu","metal"} or set(scores)!={"base","targeted"}:
        raise ValueError("missing comparison")
    if any(set(v)!=names or any(not 0<=s<math.inf for s in v.values()) for v in scores.values()):
        raise ValueError("missing or invalid scores")
    failures=[]
    results={}
    for b in ("cpu","metal"):
        versions=outputs[b]
        if set(versions)!=set(scores) or any(set(v)!=names for v in versions.values()):
            raise ValueError("incomplete lines")
        results[b]={}
        for g,group in GROUPS.items():
            good={}
            for k,rows in versions.items():
                good[k]=set()
                for t in group:
                    row=rows[t.name]
                    status=check(t,row)
                    if (type(row["ended"]) is not bool or type(row["tokens"]) is not int
                            or not 1<=row["tokens"]<=exp.LIMIT or status!=classify(t,row)["status"]
                            or row["ok"] is not (row["ended"] and exp.check_line(t,row["line"]))):
                        raise ValueError("invalid verdict")
                    if status=="correct":
                        good[k].add(t.name)
            a,c=good["base"],good["targeted"]
            r=results[b][g]=dict(base=len(a),candidate=len(c),wins=sorted(c-a),losses=sorted(a-c))
            target=g in ("primary","transfer")
            if a-c or (target and not c-a):
                failures.append(b+" "+g+" accuracy")
            if b=="cpu":
                gain=statistics.fmean(scores["base"][t.name]-scores["targeted"][t.name] for t in group)
                r["gain"]=gain
                if gain<(.01 if target else -.02):
                    failures.append(g+" loss")
    return dict(summary=results,failures=failures,passed=not failures)


def run(source,out,model,build):
    validate()
    digest=trial.read(source,"fit")["adapter_id"]
    model_id=exp.protocol(model)["model"]
    if trial.read(source,"protocol")["model"]!=model_id:
        raise ValueError("checkpoint mismatch")
    heads={"targeted":(source/"sequence.slie",digest)}
    exp.save(out/"protocol.json",dict(model=model_id,adapter=digest,source=source.name,
        policy=dict(max_losses=0,min_wins_per_xor_bank=1,min_xor_gain=.01,max_control_loss=.02),
        groups={k:[dict(name=t.name,prompt=t.prompt,target=t.target) for t in tasks] for k,tasks in GROUPS.items()}))
    outputs={}
    for b in ("metal","cpu"):
        rows=outputs[b]=exp.evaluate(model,b,heads,False,ALL)
        exp.save(out/(b+".json"),rows)
        print(b,"complete",flush=True)
    scores=exp.score(model,build,heads,ALL)
    exp.save(out/"scores.json",scores)
    result=decide(outputs,scores)
    exp.save(out/"results.json",result)
    print(result["failures"],flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source",type=Path)
    parser.add_argument("--model",type=Path,default=Path("models/qwen.gguf"))
    parser.add_argument("--build",type=Path,default=Path("build"))
    args=parser.parse_args()
    out=Path(tempfile.mkdtemp(dir="runs",prefix="confirmation-"))
    print(out,flush=True)
    run(args.source,out,args.model,args.build)
