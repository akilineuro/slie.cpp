"""Frozen comparison of first-token suppression with identical sequence repair and replay."""
import argparse
import ast
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import statistics
import subprocess
import sys
import tempfile

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from experiments import mixed_contracts as old
from experiments.mask_constants import prove
exp=old.exp
read=old.read
ARMS=("positive","signed")
BANKS={
 "snapshot":exp.tasks("snapshot_bits","active_bits",
    "changed_slot_bits flipped_hub_flags toggled_column_bits updated_pointer_mask "
    "changed_canvas_bits differing_row_flags modified_cursor_bits changed_keyboard_flags",
    "common_slot_flags shared_column_bits common_row_flags overlapping_cursor_bits",
    "merged_slot_flags combined_column_bits union_row_flags all_cursor_bits"),
 "previous":exp.tasks("previous_bits","present_bits",
    "changed_line_flags detect_signal_flips toggled_option_bits toggled_gate_flags "
    "modified_clock_bits monitor_bit_changes flag_changes_in_lane updated_control_mask",
    "shared_line_flags overlapping_option_bits mutual_clock_bits common_lane_flags",
    "combined_line_flags merged_option_bits union_clock_bits all_lane_flags")}


@dataclass(frozen=True)
class SumCase:
    name:str
    arg:str

    @property
    def prompt(self):
        return f'def {self.name}({self.arg}):\n    """Return the sum of all integers in the list."""\n    return'


SUMS=[SumCase("total_"+arg,arg) for arg in ("prices","lengths","counts","values","scores","weights","sizes","amounts")]
GROUPS={}
for label,bank in BANKS.items():
    for suffix,tasks in (("",bank[:8]),("_controls",bank[8:])):
        GROUPS[label+suffix]=[old.confirm.Paraphrase(t.name,t.left,t.right,t.target) for t in tasks]
FRESH=sum(GROUPS.values(),[])
NEW=FRESH+SUMS
ALL=NEW+old.ALL
CASES={t.name:t for t in ALL}


def check(t,line):
    if not isinstance(t,SumCase):
        return exp.check_line(t,line)
    if len(line)>128:
        return False
    try:
        expr=ast.parse(line.strip(),mode="eval").body
    except (SyntaxError,ValueError):
        return False
    return (isinstance(expr,ast.Call) and isinstance(expr.func,ast.Name) and expr.func.id=="sum"
            and not expr.keywords and len(expr.args)==1 and isinstance(expr.args[0],ast.Name)
            and expr.args[0].id==t.arg)


def guards(source):
    chosen={}
    for b in ("cpu","metal"):
        rows=read(source,b)
        for n,t in old.CASES.items():
            if isinstance(t,exp.Expression) and t.target=="&" and prove(t,rows["base"][n])["status"]=="correct":
                if prove(t,rows["mixed"][n])["status"]=="wrong":
                    chosen.setdefault(n,rows["base"][n]["line"])
    expected=set().union(*(set(v["losses"]) for v in read(source,"results")["summary"].values()))
    if not chosen or set(chosen)!=expected:
        raise ValueError("unverified retention failures")
    return chosen


def plan(source,model,build):
    history={n.split("__")[-1].removeprefix("spec_").removeprefix("alt_") for n in old.CASES}
    args={x for t in old.ALL if isinstance(t,exp.Expression) for x in (t.left,t.right)}
    if (any(t.name in history for t in NEW) or len(CASES)!=len(ALL)
            or any(x in args for t in FRESH for x in (t.left,t.right))):
        raise ValueError("fixture overlap")
    token,=exp.encode(build,model," sum")
    if read(source,"protocol")["model"]!=exp.protocol(model)["model"]:
        raise ValueError("wrong model")
    if old.select(read(source,"training"))!=read(source,"witnesses"):
        raise ValueError("changed selection")
    return dict(source=source.name,model=read(source,"protocol")["model"],suppress=token,
        arms=ARMS,replay=guards(source),training=read(source,"witnesses"),limit=exp.LIMIT,
        policy=dict(max_losses=0,min_repaired_per_training_bank=1,min_unsaturated_banks=2,
                    min_wins_per_unsaturated_bank=1,min_mean_loss_gain=.01,max_control_loss_increase=.02),
        groups={k:[t.name for t in tasks] for k,tasks in GROUPS.items()},
        fresh=[dict(name=t.name,prompt=t.prompt,target=getattr(t,"target","sum")) for t in NEW])


def train(source,out,model,build,spec):
    data=(source/"fit.txt").read_bytes()
    for n,line in sorted(spec["replay"].items()):
        prompt=CASES[n].prompt
        start=exp.encode(build,model,prompt)
        full=exp.encode(build,model,prompt+line+"\n")
        if full[:len(start)]!=start or not 1<len(full)-len(start)<=exp.LIMIT:
            raise ValueError("invalid replay encoding")
        data+=exp.lines([[len(start),*full]]).encode()
    (out/"fit.txt").write_bytes(data)
    count=len(old.REPLAY)+len(spec["replay"])
    heads={}
    for arm in ARMS:
        flags=["--suppress-first",str(spec["suppress"])] if arm=="signed" else []
        file=out/(arm+".slie")
        raw=subprocess.check_output([build/"slie-fit",model,file,"--sequence-margin","--dual-precision",
                "--protect-last",str(count),*flags],input=data,timeout=360)
        stats=dict(line.split("\t") for line in raw.decode().splitlines())
        exp.save(out/(arm+"-fit.json"),stats)
        blob=file.read_bytes()
        if (blob[:8]!=(b"SLIESGN1" if flags else b"SLIEPOS2") or blob[24:56].hex()!=spec["model"]
                or hashlib.sha256(blob[:-32]).digest()!=blob[-32:] or blob[-32:].hex()!=stats["adapter_id"]
                or float(stats["max_protected_logit_drift"])!=0 or float(stats["min_guard_margin"])<.99999):
            raise ValueError("invalid fit")
        heads[arm]=(file,stats["adapter_id"])
        print(arm,stats,flush=True)
    return heads


def evaluate(source,model,heads,b,reverse):
    history=read(source,b)["base"]
    outputs={}
    traces={}
    with exp.Engine(model,backend=b,concurrency=8 if reverse else 24,queue_limit=32,kv_bytes=96<<20) as engine:
        slots={"base":0,**{k:engine._stage(*head,exp.BASE) for k,head in heads.items()}}
        for k in reversed(slots) if reverse else slots:
            outputs[k]=dict(history) if k=="base" else {}
            traces[k]={}
            tasks=NEW if k=="base" else ALL
            if reverse:
                tasks=tasks[::-1]
            for i in range(0,len(tasks),24):
                batch=tasks[i:i+24]
                outputs[k].update(exp.generate(engine,slots[k],batch,check,trace=traces[k]))
                if any(engine.stats()[s] for s in ("active","queued","resident","reserved")):
                    raise ValueError("incomplete drain")
            print(b,k,"done",flush=True)
    return outputs,traces


def decide(outputs,scores,witnesses):
    if set(outputs)!={"cpu","metal"} or set(scores)!={"base",*ARMS} or any(
            set(r)!={t.name for t in FRESH} or any(not 0<=x<float("inf") for x in r.values()) for r in scores.values()):
        raise ValueError("incomplete scores")
    old.validate_witnesses(outputs,witnesses)
    result={}
    for arm in ARMS:
        failures=[]
        summary={}
        for b in ("cpu","metal"):
            good={}
            if set(outputs[b])!={"base",*ARMS}:
                raise ValueError("missing version")
            for k in ("base",arm):
                rows=outputs[b][k]
                if set(rows)!=set(CASES):
                    raise ValueError("missing cases")
                good[k]=set()
                for n,row in rows.items():
                    t=CASES[n]
                    if (type(row["ended"]) is not bool or type(row["tokens"]) is not int
                            or not 1<=row["tokens"]<=exp.LIMIT or row["ok"] is not (row["ended"] and check(t,row["line"]))):
                        raise ValueError("invalid line")
                    if (prove(t,row)["status"]=="correct" if isinstance(t,exp.Expression) else row["ok"]):
                        good[k].add(n)
            a,c=good["base"],good[arm]
            if a-c:
                failures.append(b+" lost answers")
            repaired={name:sorted(set(group)&(c-a)) for name,group in witnesses.items()}
            if not all(repaired.values()):
                failures.append(b+" missed training bank")
            groups={}
            opportunities=0
            for label,tasks in {**GROUPS,"sum_controls":SUMS}.items():
                names={t.name for t in tasks}
                groups[label]=dict(base=len(a&names),candidate=len(c&names),wins=sorted((c-a)&names))
                if label in BANKS and names-a:
                    opportunities+=1
                    if not (c-a)&names:
                        failures.append(b+" "+label+" no wins")
            if opportunities<2:
                failures.append(b+" insufficient unsaturated banks")
            summary[b]=dict(base=len(a),candidate=len(c),wins=sorted(c-a),losses=sorted(a-c),repairs=repaired,groups=groups)
        gains={}
        for label,tasks in GROUPS.items():
            gains[label]=statistics.fmean(scores["base"][t.name]-scores[arm][t.name] for t in tasks)
            target=label in BANKS and summary["cpu"]["groups"][label]["base"]<len(tasks)
            if gains[label]<(.01 if target else -.02):
                failures.append(label+" likelihood")
        result[arm]=dict(summary=summary,gains=gains,failures=failures,passed=not failures)
    return result


def run(source,out,model,build,reverse=False):
    spec=plan(source,model,build)
    exp.save(out/"protocol.json",spec)
    heads=train(source,out,model,build,spec)
    outputs={}
    for b in (("cpu","metal") if reverse else ("metal","cpu")):
        rows,traces=evaluate(source,model,heads,b,reverse)
        outputs[b]=rows
        exp.save(out/(b+".json"),rows)
        exp.save(out/(b+"-traces.json"),traces)
    scores=exp.score(model,build,heads,FRESH)
    exp.save(out/"scores.json",scores)
    results=decide(outputs,scores,spec["training"])
    exp.save(out/"results.json",results)
    print({k:r["failures"] for k,r in results.items()},flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source",type=Path)
    parser.add_argument("--model",type=Path,default=Path("models/qwen.gguf"))
    parser.add_argument("--build",type=Path,default=Path("build"))
    parser.add_argument("--audit",type=Path)
    args=parser.parse_args()
    if args.audit:
        with tempfile.TemporaryDirectory() as tmp:
            out=Path(tmp)
            run(args.source,out,args.model,args.build,True)
            for path in out.iterdir():
                original=args.audit/path.name
                if path.read_bytes()!=original.read_bytes() and (path.suffix!=".json" or json.loads(path.read_text())!=json.loads(original.read_text())):
                    raise ValueError("replay mismatch "+path.name)
            print("all files matched")
    else:
        out=Path(tempfile.mkdtemp(dir="runs",prefix="signed-"))
        print(out,flush=True)
        run(args.source,out,args.model,args.build)
