"""Frozen paired test of function signatures with and without a mask return contract."""
import argparse
from dataclasses import dataclass
import json
from pathlib import Path
import sys
import tempfile

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from experiments import diverse_expression as prior
from experiments.audit_diverse import audit, parse

exp=prior.exp
RULES={"^":"exactly one input","&":"both inputs","|":"at least one input"}
BANKS={
    "primary":exp.tasks("left_mask","right_mask",
        "changed_port_flags sensor_bit_changes changed_device_bits bit_changes_between_frames "
        "toggled_network_flags difference_in_alarm_bits port_toggle_mask transition_mask_for_flags "
        "changed_features_mask modified_status_flags switches_flipped_mask delta_bit_positions",
        "shared_port_flags common_sensor_bits device_bits_in_both mutual_frame_bits shared_network_flags common_alarm_bits",
        "all_set_port_bits merge_sensor_flags union_device_bits frame_flags_combined all_network_flags combined_alarm_flags"),
    "transfer":exp.tasks("before_bits","after_bits",
        "changed_lane_bits changed_channel_flags relay_bit_changes mode_bits_toggled "
        "flipped_board_bits led_bit_difference toggled_panel_flags differing_pixel_flags "
        "changed_button_mask filter_bit_delta status_changes_mask register_toggle_bits",
        "common_lane_bits shared_channel_flags relay_bits_in_both shared_mode_flags board_bit_intersection common_led_flags",
        "union_lane_bits merge_channel_flags relay_bits_combined either_mode_flags joined_board_bits combine_led_flags")
}


@dataclass(frozen=True)
class Contract(exp.Expression):
    @property
    def prompt(self):
        return (f"def {self.name.removeprefix('spec_')}({self.left}, {self.right}):\n"
                f'    """Return the integer mask of bits set in {RULES[self.target]}."""\n    return')

    @property
    def prefix(self):
        return self.prompt+" "+self.left


GROUPS={}
for label,bank in BANKS.items():
    for suffix,subset in (("",bank[:12]),("_controls",bank[12:])):
        GROUPS["bare_"+label+suffix]=subset
        GROUPS[label+suffix]=[Contract("spec_"+t.name,t.left,t.right,t.target) for t in subset]
ALL=sum(GROUPS.values(),[])


def validate():
    history={t.name for t in prior.ALL+exp.CASES}
    if len({t.name for t in ALL})!=96 or any(t.name in history for t in ALL):
        raise ValueError("name overlap")
    trained={x for k in ("train","alternate","replay") for t in prior.GROUPS[k] for x in (t.left,t.right)}
    if any(trained.intersection((t.left,t.right)) for t in BANKS["transfer"]):
        raise ValueError("argument leak")


def reference(t,build,model):
    start=exp.encode(build,model,t.prompt)
    left=exp.encode(build,model,t.prompt+" "+t.left)
    op=exp.encode(build,model,t.prompt+" "+t.left+" "+t.target)
    full=exp.encode(build,model,t.prompt+exp.answer(t)+"\n")
    if not (left[:len(start)]==start and op[:-1]==left and full[:len(op)]==op
            and len(start)<len(left)<len(full)-2 and len(full)-len(start)<=exp.LIMIT):
        raise ValueError("operator boundary")
    return dict(ids=full[len(start):],operator=len(left)-len(start))


def divergence(t,row,events,ref):
    if not events or len(events)>exp.LIMIT or row['tokens']!=len(events):
        raise ValueError("invalid trace")
    buf=b""
    for i,(token,piece,finish) in enumerate(events):
        if (type(token)!=int or token<0 or finish not in (None,"length","stop")
                or (finish=="length" and i+1!=exp.LIMIT) or (finish=="stop" and piece)):
            raise ValueError("invalid event")
        buf+=bytes.fromhex(piece)
        if (i==len(events)-1)!=(finish is not None or b"\n" in buf):
            raise ValueError("invalid boundary")
    line=buf.split(b"\n")[0].decode(errors="replace")
    ended=b"\n" in buf or finish=="stop"
    good=ended and parse(line,(t.left,t.right))==t.target
    if row["line"]!=line or row["ok"] is not good or row["ended"] is not ended:
        raise ValueError("inconsistent trace")
    for i,((token,_,_),expected) in enumerate(zip(events,ref["ids"])):
        if token!=expected:
            pos=ref["operator"]
            return dict(index=i,expected=expected,actual=token,
                        stage="before" if i<pos else "operator" if i==pos else "after")
    if not good or len(events)!=len(ref["ids"]):
        raise ValueError("invalid canonical trace")
    return dict(stage="exact")


def measure(model,backend,heads,refs,reverse):
    rows,traces,details={},{},{}
    with exp.Engine(model,backend=backend,concurrency=8 if reverse else 24,kv_bytes=96<<20) as engine:
        versions={"base":0,**{k:engine._stage(path,digest,exp.BASE) for k,(path,digest) in heads.items()}}
        for k in reversed(versions) if reverse else versions:
            rows[k],traces[k]={},{}
            tasks=ALL[::-1] if reverse else ALL
            for offset in range(0,len(tasks),24):
                rows[k].update(exp.generate(engine,versions[k],tasks[offset:offset+24],exp.check_line,trace=traces[k]))
                if any(engine.stats()[stat] for stat in ("active","queued","resident","reserved")):
                    raise ValueError("leaked request")
            details[k]={t.name:divergence(t,rows[k][t.name],traces[k][t.name],refs[t.name]) for t in ALL}
    return rows,traces,details


def run(root,out,model,build,reverse):
    def read(k):
        return json.loads((root/(k+".json")).read_text())
    validate()
    audit(root)
    if read("protocol")!=prior.protocol(model):
        raise ValueError("source protocol")
    heads={k:(root/(k+".slie"),read(k+"-fit")["adapter_id"]) for k in prior.ARMS}
    exp.save(out/"protocol.json",dict(source=root.name,model=read("protocol")["model"],
        heads={k:v[1] for k,v in heads.items()},policy=exp.POLICY,limit=exp.LIMIT,
        groups={k:[dict(name=t.name,prompt=t.prompt,target=t.target) for t in group] for k,group in GROUPS.items()}))
    refs={t.name:reference(t,build,model) for t in ALL}
    exp.save(out/"refs.json",refs)
    outputs={}
    for b in (("cpu","metal") if reverse else ("metal","cpu")):
        rows,traces,details=measure(model,b,heads,refs,reverse)
        for key,data in [("",rows),("-traces",traces),("-diff",details)]:
            exp.save(out/(b+key+".json"),data)
        print(b,"complete",flush=True)
        outputs[b]={k:{**r,**rows[k]} for k,r in read(b).items()}
    scores=exp.score(model,build,heads,ALL)
    exp.save(out/"scores.json",scores)
    combined={k:{**r,**scores[k]} for k,r in read("scores").items()}
    groups={**{"prior_"+k if k not in ("general","train","alternate") else k:v for k,v in prior.GROUPS.items()},**GROUPS}
    result=exp.decide(outputs,combined,None,groups=groups,jobs=prior.ARMS,
                      repairs={k:(v,read("witnesses")[k]) for k,v in prior.ARMS.items()})
    exp.save(out/"results.json",result)
    print("fresh contract criteria",result["passed"],flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source",type=Path)
    parser.add_argument("--model",type=Path,default=Path("models/qwen.gguf"))
    parser.add_argument("--build",type=Path,default=Path("build"))
    parser.add_argument("--audit",type=Path)
    args=parser.parse_args()
    if args.audit:
        with tempfile.TemporaryDirectory() as directory:
            out=Path(directory)
            run(args.source,out,args.model,args.build,True)
            for path in out.iterdir():
                if json.loads(path.read_text())!=json.loads((args.audit/path.name).read_text()):
                    raise ValueError("replay mismatch "+path.name)
            print("all records matched")
    else:
        out=Path(tempfile.mkdtemp(dir="runs",prefix="contract-"))
        print(out,flush=True)
        run(args.source,out,args.model,args.build,False)
