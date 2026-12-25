"""Independent read-only checks for the paired expression trial. Never evaluate generated code."""
import argparse
import ast
import hashlib
import json
import math
from pathlib import Path
import statistics

# Entries ordered by input bits 00, 01, 10, 11.
TABLE={"^":(0,1,1,0),"&":(0,0,0,1),"|":(0,1,1,1)}
OPS={ast.BitAnd:"&",ast.BitOr:"|",ast.BitXor:"^"}


def require(condition,reason):
    if not condition:
        raise ValueError(reason)


def operands(text):
    tree=ast.parse(text+" 0")
    fn=tree.body[0]
    require(len(tree.body)==1 and isinstance(fn,ast.FunctionDef) and len(fn.args.args)==2,"bad fixture")
    return fn.name,tuple(a.arg for a in fn.args.args)


def parse(line,args):
    if not isinstance(line,str) or len(line)>128 or any(c not in "abcdefghijklmnopqrstuvwxyz_ &|^()\t" for c in line):
        return None
    line=line.strip(" \t")
    if line.startswith("(") and line.endswith(")"):
        line=line[1:-1].strip(" \t")
    if "(" in line or ")" in line:
        return None
    try:
        op=ast.parse(line,mode="eval").body
    except SyntaxError:
        return None
    if (isinstance(op,ast.BinOp) and isinstance(op.left,ast.Name) and isinstance(op.right,ast.Name)
            and {op.left.id,op.right.id}==set(args)):
        return OPS.get(type(op.op))


def calculate(symbol,x,y):
    return sum(bit*(1<<i) for i,bit in enumerate(
        TABLE[symbol][2*((x>>j)&1)+((y>>j)&1)] for j in range(4)))


def audit(root,probe=None):
    def read(name):
        return json.loads((root/(name+".json")).read_text())
    protocol=read("protocol")
    groups=protocol["groups"]
    tasks={t["name"]:t for group in groups.values() for t in group}
    require(len(tasks)==sum(map(len,groups.values()))==196,"missing tasks")
    expressions={t["name"]:operands(t["prompt"]) for k,group in groups.items() if k!="general" for t in group}
    anchors={expressions[t["name"]][0] for group in ("train","alternate","replay") for t in groups[group]}
    fresh=set()
    for group in ("primary","transfer","primary_controls","transfer_controls"):
        for t in groups[group]:
            name,args=expressions[t["name"]]
            require(name not in anchors|fresh,"evaluation overlap")
            fresh.add(name)
            if group.startswith("transfer"):
                require(all(set(args).isdisjoint(expressions[t["name"]][1]) for label in ("train","alternate","replay")
                            for t in groups[label]),"argument leak")
    raw=read("training-lines")
    witnesses=read("witnesses")
    require(set(witnesses)=={"fixed","varied"},"conditions")
    matched={}
    for key,label in (("fixed","train"),("varied","alternate")):
        chosen=witnesses[key]
        matched[key]={}
        require(set(chosen)<=set(t["name"] for t in groups[label]),"unexpected training example")
        for name,w in chosen.items():
            fn,args=expressions[name]
            row=raw["q8"][name]
            require(row==raw["float"][name] and row["ended"] and not row["ok"],"not stable")
            op=parse(row["line"],args)
            require(op in ("&","|") and tasks[name]["oracle"]=="^","invalid repair")
            x,y=w["x"],w["y"]
            require(0<=x<16 and 0<=y<16 and calculate(op,x,y)==w["got"]!=w["expected"]==calculate("^",x,y),
                    "false witness")
            matched[key][fn]=op
        data=(root/(key+".txt")).read_text().splitlines()
        require(len(data)==len(chosen)+len(groups["replay"]),"fit cardinality")
        if key=="fixed":
            replay=data[len(chosen):]
        else:
            require(replay==data[len(chosen):],"different replay")
        artifact=(root/(key+".slie")).read_bytes()
        stats=read(key+"-fit")
        require(artifact[24:56].hex()==protocol["model"] and hashlib.sha256(artifact[:-32]).digest()==artifact[-32:]
                and artifact[-32:].hex()==stats["adapter_id"],"adapter identity")
    require(matched["fixed"]==matched["varied"] and len(matched["fixed"])>=2,"unpaired repairs")
    require(len({expressions[name][1] for name in witnesses["varied"]})>=2,"missing variation")
    scores=read("scores")
    report=read("results")
    for backend in ("cpu","metal"):
        rows=read(backend)
        require(set(rows)=={"base","fixed","varied"},"version coverage")
        for version,output in rows.items():
            require(set(output)==set(tasks),"line coverage")
            for name,(_,args) in expressions.items():
                line=output[name]
                got=parse(line["line"],args)
                valid=line["ended"] and got is not None and TABLE[got]==TABLE[tasks[name]["oracle"]]
                require(valid is line["ok"],"bad expression verdict "+name)
        for version,label in (("fixed","train"),("varied","alternate")):
            result=report["backends"][backend][version]
            valid=True
            for group,cases in groups.items():
                def correct(v):
                    return {t["name"] for t in cases if rows[v][t["name"]]["ok"]}
                base,trial=correct("base"),correct(version)
                summary=result["summary"][group]
                require(summary["base"]==len(base) and summary["candidate"]==len(trial)
                        and sorted(base-trial)==summary["losses"] and sorted(trial-base)==summary["wins"],
                        "count mismatch")
                valid &= not base-trial
                if group==label:
                    valid &= bool((trial-base)&witnesses[version].keys())
                if group in ("primary","transfer"):
                    valid &= bool(trial-base)
                if backend=="cpu" and group!="general":
                    gain=statistics.mean(scores["base"][t["name"]]-scores[version][t["name"]] for t in cases)
                    require(math.isclose(gain,summary["mean_nll_gain"],abs_tol=1e-12),"NLL mismatch")
                    if group in ("primary","transfer"):
                        valid &= gain>=.01
                    if group.endswith("controls"):
                        valid &= gain>=-.02
            require(valid==(not result["failures"]),"gate mismatch")
    for key in witnesses:
        require(report["passed"][key]==all(not report["backends"][b][key]["failures"]
                                           for b in ("cpu","metal")),"combined verdict")
    if probe is not None:
        source=json.loads((probe/"source.json").read_text())
        require(source==dict(source=root.name,checkpoint=protocol["model"],
                heads={k:read(k+"-fit")["adapter_id"] for k in witnesses}),"probe identity")
        names={t["name"] for g in ("primary","transfer","primary_controls","transfer_controls")
               for t in groups[g]}
        checked=0
        for backend in ("cpu","metal"):
            versions=json.loads((probe/(backend+".json")).read_text())
            require(set(versions)=={"base","fixed","varied"},"probe versions")
            for steps in versions.values():
                require(set(steps)=={"operand","operator"},"probe steps")
                for step,lines in steps.items():
                    require(set(lines)==names,"probe coverage")
                    for name,line in lines.items():
                        args=expressions[name][1]
                        target=tasks[name]["oracle"]
                        cue=" "+args[0]+(" "+target if step=="operator" else "")
                        valid=line["ended"] and parse(cue+line["line"],args)==target
                        require(valid is line["ok"],"probe verdict "+name)
                        checked+=1
        print("Verified",checked,"cued verdicts")
    print("Verified",len(matched["fixed"]),"paired witnesses,",len(expressions)*6,
          "expression verdicts, all group counts and decisions",report["passed"])


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root",type=Path)
    parser.add_argument("--probe",type=Path)
    args=parser.parse_args()
    audit(args.root,args.probe)
