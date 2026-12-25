"""Independent confirmation with frozen adapters and an isolated suppression ablation."""
import argparse
import ast
from dataclasses import dataclass
import hashlib
from pathlib import Path
import statistics
import struct
import sys
import tempfile

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from experiments import signed_margin as trial
exp=trial.exp
read=trial.read

@dataclass(frozen=True)
class Reworded(exp.Expression):
    @property
    def prompt(self):
        condition={"^":"the bits are unequal","&":"the two bits are both one","|":"at least one bit is one"}[self.target]
        return (f"def {self.name}({self.left}, {self.right}):\n"
                f'    """Return an integer. At each bit position write 1 when {condition} and 0 otherwise."""\n    return')


@dataclass(frozen=True)
class BitSum(trial.SumCase):
    @property
    def prompt(self):
        return (f"def {self.name}({self.arg}):\n"
                '    """Return the number of ones in this list of zero and one bits."""\n    return')


BANKS={
 "original":exp.tasks("recorded_bits","incoming_bits",
    "changed_touch_bits flipped_alarm_flags modified_segment_mask changed_rank_flags "
    "toggled_channel_bits field_bit_changes changed_module_flags difference_in_push_bits",
    "shared_touch_flags overlapping_segment_bits intersection_of_alarm_flags common_rank_flags",
    "merge_touch_flags segment_flag_union combined_rank_flags either_module_flags"),
 "reworded":exp.tasks("past_bits","future_bits",
    "modified_group_flags changed_layout_bits shifted_power_flags toggled_pixel_bits "
    "updated_sensor_bits changed_line_options modified_display_bits changed_codec_flags",
    "common_group_flags shared_layout_bits overlapping_power_flags intersect_pixel_bits",
    "merged_group_flags joined_layout_bits union_of_power_flags combine_pixel_bits")}
GROUPS={}
for label,bank in BANKS.items():
    cls=Reworded if label=="reworded" else trial.old.confirm.Paraphrase
    for suffix,tasks in (("",bank[:8]),("_controls",bank[8:])):
        GROUPS[label+suffix]=[cls(t.name,t.left,t.right,t.target) for t in tasks]
MASKS=sum(GROUPS.values(),[])
GROUPS["sum_controls"]=[trial.SumCase("add_"+arg,arg) for arg in
                        ("heights","distances","volumes","samples","deltas","durations","items","totals")]
GROUPS["bit_controls"]=[BitSum("count_ones_in_"+arg,arg) for arg in
                        ("bits","active_bits","signal_bits","stream","input_bits","data","mask_bits","entries")]
ALL=sum(GROUPS.values(),[])


def verify(t,line):
    if not isinstance(t,BitSum) or trial.check(t,line):
        return trial.check(t,line)
    if len(line)>128:
        return False
    try:
        node=ast.parse(line.strip(),mode="eval").body
    except (SyntaxError,ValueError):
        return False
    return (isinstance(node,ast.Call) and isinstance(node.func,ast.Attribute) and node.func.attr=="count"
            and isinstance(node.func.value,ast.Name) and node.func.value.id==t.arg and not node.keywords
            and len(node.args)==1 and isinstance(node.args[0],ast.Constant)
            and type(node.args[0].value) is int and node.args[0].value==1)


def ablate(file,digest,token):
    blob=bytearray(file.read_bytes())
    if (blob[:8]!=b"SLIESGN1" or hashlib.sha256(blob[:-32]).digest()!=blob[-32:] or blob[-32:].hex()!=digest):
        raise ValueError("wrong signed artifact")
    width,vocab,rank,scale=struct.unpack_from("<IIIf",blob,8)
    if not 0<rank<=min(width,vocab) or scale!=rank or len(blob)!=152+4*rank*(width+vocab):
        raise ValueError("shape mismatch")
    neg=[i for i,(v,) in enumerate(struct.iter_unpack("<f",blob[120+4*width*rank:-32])) if v<0]
    if len(neg)!=1 or neg[0]//rank!=token:
        raise ValueError("wrong suppressed token")
    start=120+4*width*(neg[0]%rank)
    blob[start:start+4*width]=bytes(4*width)
    blob[56:88]=hashlib.sha256(b"diagnostic-only/zero-negative-projection/"+bytes.fromhex(digest)).digest()
    blob[-32:]=hashlib.sha256(blob[:-32]).digest()
    return blob


def measure(engine,slot,tasks):
    rows={}
    traces={}
    for i in range(0,len(tasks),24):
        rows.update(exp.generate(engine,slot,tasks[i:i+24],verify,trace=traces))
    if any(engine.stats()[n] for n in ("active","resident","reserved","queued")):
        raise ValueError("failed drain")
    return rows,traces


def judge(data,scores):
    versions={"base","signed","positive","ablation"}
    if set(data)!={"metal","cpu"} or set(scores)!={"base","positive","signed"}:
        raise ValueError("coverage")
    if any(set(rows)!={t.name for t in MASKS} or any(not 0<=v<float("inf") for v in rows.values()) for rows in scores.values()):
        raise ValueError("invalid scores")
    failures=[]
    summary={}
    for b,rows in data.items():
        if set(rows)!=versions or any(set(v)!={t.name for t in ALL} for v in rows.values()):
            raise ValueError("missing generation")
        summary[b]={}
        opportunities=0
        for g,tasks in GROUPS.items():
            good={}
            for k,lines in rows.items():
                good[k]=set()
                for t in tasks:
                    r=lines[t.name]
                    if (type(r["ended"]) is not bool or type(r["tokens"]) is not int or not 1<=r["tokens"]<=exp.LIMIT
                            or r["ok"] is not (r["ended"] and verify(t,r["line"]))):
                        raise ValueError("bad completion")
                    if (trial.prove(t,r)["status"]=="correct" if t in MASKS else r["ok"]):
                        good[k].add(t.name)
            a,c=good["base"],good["signed"]
            entry=summary[b][g]=dict(counts={k:len(v) for k,v in good.items()},wins=sorted(c-a),
                                     losses=sorted(a-c),wins_vs_ablated=sorted(c-good["ablation"]))
            target=g in BANKS and len(a)<len(tasks)
            opportunities+=int(target)
            if a-c or (target and not c-a):
                failures.append(b+" "+g+" accuracy")
            if b=="cpu" and tasks[0] in MASKS:
                gain=statistics.fmean(scores["base"][t.name]-scores["signed"][t.name] for t in tasks)
                entry["gain"]=gain
                if gain<(.01 if target else -.02):
                    failures.append(g+" likelihood")
        if opportunities!=2:
            failures.append(b+" insufficient opportunities")
    return dict(summary=summary,failures=failures,passed=not failures)


def run(source,out,model,build):
    history={t.name.split("__")[-1].removeprefix("spec_").removeprefix("alt_") for t in trial.ALL}
    args={x for t in trial.ALL if isinstance(t,exp.Expression) for x in (t.left,t.right)}
    if (len({t.prompt for t in ALL})!=len(ALL) or any(t.name in history for t in ALL)
            or any(x in args for t in MASKS for x in (t.left,t.right))):
        raise ValueError("overlap")
    heads={arm:(source/(arm+".slie"),read(source,arm+"-fit")["adapter_id"]) for arm in trial.ARMS}
    spec=read(source,"protocol")
    if spec["model"]!=exp.protocol(model)["model"]:
        raise ValueError("wrong model")
    blob=ablate(*heads["signed"],spec["suppress"])
    exp.save(out/"protocol.json",dict(source=source.name,checkpoint=spec["model"],policy=spec["policy"],
        adapters={k:v[1] for k,v in heads.items()},ablation=blob[-32:].hex(),
        groups={k:[dict(name=t.name,prompt=t.prompt,target=getattr(t,"target","sum")) for t in group]
                for k,group in GROUPS.items()}))
    data={}
    with tempfile.TemporaryDirectory() as tmp:
        file=Path(tmp)/"ablation.slie"
        file.write_bytes(blob)
        for b in ("metal","cpu"):
            rows=data[b]={}
            traces={}
            with exp.Engine(model,backend=b,concurrency=24,kv_bytes=96<<20) as engine:
                for k,slot in {"base":0,**{k:engine._stage(*h,exp.BASE) for k,h in heads.items()}}.items():
                    rows[k],traces[k]=measure(engine,slot,ALL)
            with exp.Engine(model,backend=b,concurrency=8,queue_limit=32,kv_bytes=96<<20) as engine:
                slot=engine._stage(file,blob[-32:].hex(),exp.BASE)
                rows["ablation"],traces["ablation"]=measure(engine,slot,ALL[::-1])
            exp.save(out/(b+".json"),rows)
            exp.save(out/(b+"-traces.json"),traces)
            print(b,"done",flush=True)
    scores=exp.score(model,build,heads,MASKS)
    exp.save(out/"scores.json",scores)
    result=judge(data,scores)
    exp.save(out/"results.json",result)
    print(result["failures"])


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source",type=Path)
    parser.add_argument("--model",type=Path,default=Path("models/qwen.gguf"))
    parser.add_argument("--build",type=Path,default=Path("build"))
    args=parser.parse_args()
    out=Path(tempfile.mkdtemp(dir="runs",prefix="confirm-signed-"))
    print(out,flush=True)
    run(args.source,out,args.model,args.build)
