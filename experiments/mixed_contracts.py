"""Train on verified failures from two wordings. Preserve the entire previous test bank."""
import argparse
from dataclasses import dataclass
from pathlib import Path
import sys
import tempfile
import json
import statistics
import math

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from experiments import paired_contracts as paired

confirm=paired.old
prior=confirm.trial
trainer=prior.old
exp=trainer.exp
read=prior.read
WORDINGS=("mask","step","step_int","novel")
RULES={"^":"different","&":"both set","|":"not both zero"}


@dataclass(frozen=True)
class Case(paired.Pair):
    @property
    def prompt(self):
        if self.condition!="novel":
            return super().prompt
        return (f"def {self.function}({self.left}, {self.right}):\n"
                f'    """Build an integer whose ones mark positions where the two bits are {RULES[self.target]}."""\n    return')


BANKS={
 "primary":exp.tasks("before_bits","after_bits",
     "changed_event_bits flipped_link_flags altered_field_mask modified_zone_bits changed_line_mask toggled_pin_flags",
     "common_event_flags shared_link_bits common_zone_mask","union_event_bits merged_link_flags combined_zone_mask"),
 "transfer":exp.tasks("saved_bits","live_bits",
     "modified_access_bits changed_panel_flags toggled_output_bits flipped_tile_flags changed_config_bits differing_node_bits",
     "common_access_flags shared_panel_bits intersect_node_flags","combined_access_flags union_panel_bits merged_node_flags")}
GROUPS={}
for label,bank in BANKS.items():
    for c in WORDINGS:
        for suffix,group in (("",bank[:6]),("_controls",bank[6:])):
            GROUPS[label+"_"+c+suffix]=[Case(c+"__"+t.name,t.left,t.right,t.target,c,t.name) for t in group]
FRESH=sum(GROUPS.values(),[])
PAST=prior.ALL+confirm.ALL+sum([paired.GROUPS[c] for c in paired.CONDITIONS if c!="step"],[])
ALL=FRESH+PAST
CASES={t.name:t for t in ALL}
CANDIDATES=confirm.GROUPS["primary"]+confirm.GROUPS["transfer"]
REPLAY=trainer.REPLAY+sorted(prior.previous.REGRESSIONS)


def validate():
    names={t.name.split("__")[-1].removeprefix("spec_").removeprefix("alt_") for t in PAST+exp.CASES}
    args={x for t in PAST if isinstance(t,exp.Expression) for x in (t.left,t.right)}
    if (len(CASES)!=len(ALL) or len({t.prompt for t in ALL})!=len(ALL)
            or any(t.function in names for t in FRESH)
            or any(x in args for t in BANKS["transfer"] for x in (t.left,t.right))
            or any(confirm.check(t,dict(ended=True,line=exp.answer(t)))!="correct" for t in FRESH)):
        raise ValueError("overlap or invalid reference")


def select(raw):
    selected=trainer.select(raw)
    for label in BANKS:
        bank={}
        for t in confirm.GROUPS[label]:
            w={mode:paired.diagnose(t,raw[mode][t.name]) for mode in ("q8","float")}
            if all(w.values()):
                bank[t.name]=w
            if len(bank)==4:
                break
        if len(bank)!=4:
            raise ValueError("too few independently witnessed failures")
        selected["step_"+label]=bank
    return selected


def manifest(root,confirmation,grid,model):
    validate()
    digest=read(root,"fit")["adapter_id"]
    checkpoint=exp.protocol(model)["model"]
    for directory in (confirmation,grid):
        spec=read(directory,"protocol")
        if spec["adapter"]!=digest or spec["model"]!=checkpoint:
            raise ValueError("provenance")
    if read(grid,"protocol")["confirmation"]!=confirmation.name or read(root,"protocol")["replay"]!=REPLAY:
        raise ValueError("prior trial mismatch")
    return dict(original=digest,model=checkpoint,replay=REPLAY,selection="original eight plus first four diagnosed per step bank across both CPU modes",
        policy=dict(min_repairs_per_bank=1,max_losses=0,min_wins_per_fresh_xor_group=1,min_mean_loss_gain=.01,max_control_loss_increase=.02),
        fresh={k:[t.name for t in g] for k,g in GROUPS.items()},limit=exp.LIMIT,
        tasks=[dict(name=t.name,prompt=t.prompt,oracle=getattr(t,"target",None)) for t in ALL])


def train(root,model,build,out):
    raw=exp.reproduce(model,trainer.TRAIN+CANDIDATES+[CASES[n] for n in REPLAY])
    exp.save(out/"training.json",raw)
    selected=select(raw)
    if any(selected[k]!=v for k,v in read(root,"witnesses").items()):
        raise ValueError("original witnesses changed")
    heads,selected,raw=trainer.fit_examples(model,build,out,REPLAY,selected,raw,CASES)
    data=(out/"fit.txt").read_bytes().splitlines()
    if data[:8]+data[-8:]!=(root/"fit.txt").read_bytes().splitlines():
        raise ValueError("original inputs changed")
    return heads["sequence"],selected,raw


def cached(root,confirmation,grid,b):
    old,conf,paired_rows=[read(p,b) for p in (root,confirmation,grid)]
    return {k:{**old[k],**conf[k],**{n:r for n,r in paired_rows[k].items() if not n.startswith("step__")}}
            for k in ("base","targeted")}


def run(root,confirmation,grid,out,model,build,reverse):
    spec=manifest(root,confirmation,grid,model)
    exp.save(out/"protocol.json",spec)
    head,selected,raw=train(root,model,build,out)
    heads={"targeted":(root/"sequence.slie",spec["original"]),"mixed":head}
    outputs={}
    for b in (("cpu","metal") if reverse else ("metal","cpu")):
        rows=exp.evaluate(model,b,heads,reverse,FRESH)
        with exp.Engine(model,backend=b,concurrency=8 if reverse else 24,queue_limit=32,kv_bytes=96<<20) as engine:
            slot=engine._stage(*head,exp.BASE)
            rows["mixed"].update(exp.batch(engine,slot,PAST[::-1] if reverse else PAST))
        for k,v in cached(root,confirmation,grid,b).items():
            rows[k].update(v)
        if b=="cpu" and any(rows["base"][n]!=v for n,v in raw["q8"].items()):
            raise ValueError("base generation mismatch")
        outputs[b]=rows
        exp.save(out/(b+".json"),rows)
        print(b,"complete",flush=True)
    scores=exp.score(model,build,heads,FRESH)
    exp.save(out/"scores.json",scores)
    result=judge(outputs,scores,selected)
    exp.save(out/"results.json",result)
    print(result["failures"],flush=True)


def validate_witnesses(outputs,selected):
    if set(selected)!={"primary","transfer","step_primary","step_transfer"} or any(len(v)!=4 for v in selected.values()):
        raise ValueError("invalid selection")
    for label,bank in selected.items():
        step=label.startswith("step_")
        allowed=confirm.GROUPS[label[5:]] if step else trainer.prev.GROUPS[label]
        if not set(bank)<={t.name for t in allowed}:
            raise ValueError("unmatched repair names")
        for n,w in bank.items():
            if set(w)!={"q8","float"} or not all(w.values()):
                raise ValueError("missing dual witness")
            base=outputs["cpu"]["base"][n]
            expected=paired.diagnose(CASES[n],base) if step else confirm.classify(CASES[n],base)
            if expected!=w["q8"] or (not step and any(v["status"]!="wrong" for v in w.values())):
                raise ValueError("witness mismatch")


def judge(outputs,scores,selected):
    arms={"base","targeted","mixed"}
    if set(outputs)!={"cpu","metal"} or set(scores)!=arms or any(set(r)!={t.name for t in FRESH}
            or any(not 0<=v<math.inf for v in r.values()) for r in scores.values()):
        raise ValueError("missing measurements")
    validate_witnesses(outputs,selected)
    failures=[]
    summary={}
    for b in ("cpu","metal"):
        versions=outputs[b]
        if set(versions)!=arms or any(set(r)!=set(CASES) for r in versions.values()):
            raise ValueError("missing generation")
        correct={}
        for k,rows in versions.items():
            correct[k]=set()
            for n,r in rows.items():
                t=CASES[n]
                if isinstance(t,exp.Expression):
                    ok=paired.verify(t,r)=="correct"
                else:
                    ok=r["ended"] and exp.check_line(t,r["line"])
                    if ok is not r["ok"]:
                        raise ValueError("invalid general verdict")
                if ok:
                    correct[k].add(n)
        a,c=correct["base"],correct["mixed"]
        if a-c:
            failures.append(b+" lost answers")
        repairs={}
        for label,bank in selected.items():
            repairs[label]=sorted(n for n in bank if n in c-a and
                (paired.diagnose(CASES[n],versions["base"][n]) if label.startswith("step_") else
                 confirm.check(CASES[n],versions["base"][n])=="wrong"))
            if not repairs[label]:
                failures.append(b+" "+label+" no repairs")
        groups={}
        for g,group in GROUPS.items():
            names={t.name for t in group}
            groups[g]={k:len(names&v) for k,v in correct.items()}
            if not g.endswith("_controls") and not names&(c-a):
                failures.append(b+" "+g+" no wins")
        summary[b]=dict(base=len(a),mixed=len(c),wins=sorted(c-a),losses=sorted(a-c),repairs=repairs,groups=groups,
                        lost_vs_targeted=sorted(correct["targeted"]-c))
    gains={}
    for g,group in GROUPS.items():
        gains[g]=statistics.fmean(scores["base"][t.name]-scores["mixed"][t.name] for t in group)
        if gains[g]<(-.02 if g.endswith("_controls") else .01):
            failures.append(g+" loss")
    return dict(summary=summary,gains=gains,failures=failures,passed=not failures)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    for key in ("source","confirmation","grid"):
        parser.add_argument(key,type=Path)
    parser.add_argument("--model",type=Path,default=Path("models/qwen.gguf"))
    parser.add_argument("--build",type=Path,default=Path("build"))
    parser.add_argument("--audit",type=Path)
    args=parser.parse_args()
    def execute(out,reverse):
        run(args.source,args.confirmation,args.grid,out,args.model,args.build,reverse)
    if args.audit:
        with tempfile.TemporaryDirectory() as tmp:
            out=Path(tmp)
            execute(out,True)
            for path in out.iterdir():
                saved=args.audit/path.name
                if path.read_bytes()!=saved.read_bytes() and (path.suffix!=".json" or json.loads(path.read_text())!=json.loads(saved.read_text())):
                    raise ValueError("replay mismatch "+path.name)
            print("all files matched")
    else:
        out=Path(tempfile.mkdtemp(dir="runs",prefix="mixed-contracts-"))
        print(out,flush=True)
        execute(out,False)
