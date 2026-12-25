"""Offline single-token repair using verified failures and protected control prefixes."""
import argparse
import hashlib
from pathlib import Path
import struct
import subprocess
import sys
import tempfile

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from experiments import ending_validation as prev
from experiments.mask_constants import prove

exp,read,old,gate = prev.exp,prev.read,prev.old,prev.gate


def payload(ending,model,build):
    if read(ending,"protocol")!=prev.protocol(ending) or read(ending,"results")["passed"] is not False:
        raise ValueError("expected rejected parent")
    rows = {b:read(ending,b)["ending"] for b in old.BACKENDS}
    passed = {b:old.correct(rows[b],prev.FRESH,read(ending,b+"-traces")["ending"]) for b in rows}
    repairs,anchors,evidence = [],[],{}
    def position(t,grouped):
        record = old.encode(build,model,t,grouped)
        token, = exp.encode(build,model," "+t.target)
        start = record.index(token,record[0]+1)
        return [start-1,*record[1:start+1]]
    for t in prev.GROUPS["unlimited"]:
        failed = [b for b in rows if t.name not in passed[b]]
        if not failed:
            continue
        proof = {b:prove(t,rows[b][t.name]) for b in failed}
        if any(v["status"]!="wrong" for v in proof.values()):
            raise ValueError("unverified failure")
        record = position(t,False)
        for b in failed:
            trace = read(ending,b+"-traces")["ending"][t.name]
            prefix = exp.encode(build,model,t.prompt)
            at = record[0]-len(prefix)
            if prefix+[r[0] for r in trace[:at]]!=record[1:-1] or trace[at][0]==record[-1]:
                raise ValueError("failure outside operator")
        repairs.append(record)
        evidence[t.name] = proof
    if not repairs:
        raise ValueError("no repair targets")
    for t in prev.GROUPS["unlimited_controls"]+gate.GROUPS["unlimited_controls"]:
        anchors.append(position(t,False))
    for n in read(ending,"plan")["training"]:
        anchors.append(position(gate.prior.CASES[n],True))
    anchors.extend(position(t,True) for t in gate.GROUPS["unlimited"])
    return exp.lines(repairs+anchors),len(anchors),evidence


def validate(parent,child,token):
    if len(parent)<160 or hashlib.sha256(parent[:-32]).digest()!=parent[-32:]:
        raise ValueError("invalid parent digest")
    width,vocab,rank,_ = struct.unpack_from("<IIIf",parent,8)
    if not width or not rank or len(parent)!=160+4*rank*(width+vocab):
        raise ValueError("invalid parent dimensions")
    if (parent[:8]!=b"SLIEGAT1" or child[:56]!=parent[:56] or child[88:120]!=parent[-32:]
            or not 0<=token<vocab or len(child)!=len(parent) or
            hashlib.sha256(child[:-32]).digest()!=child[-32:]):
        raise ValueError("invalid child lineage")
    row = struct.unpack_from(f"<{rank}f",parent,120+4*rank*(width+token))
    component = row.index(1.)
    start = 120+4*width*component
    end = start+4*width
    if (parent[120:start]!=child[120:start] or parent[end:-32]!=child[end:-32] or
            child[start:end]==parent[start:end]):
        raise ValueError("unexpected factor changes")
    return component


def replay_lost(ending,rejected,model,build):
    # Restrict feedback to the already scored Metal history. The validation
    # prompts remain excluded from both training and replay.
    from experiments.gate_divergence import divergent_position
    before,after = [read(path,"metal-history") for path in (ending,rejected)]
    left,right = [read(path,"metal-history-traces") for path in (ending,rejected)]
    keys = {t.name for t in gate.HISTORY}
    good = old.correct(before,gate.HISTORY,left)
    kept = old.correct({n:after[n] for n in keys},gate.HISTORY,{n:right[n] for n in keys})
    records = {}
    token, = exp.encode(build,model," ^")
    for t in gate.HISTORY:
        n = t.name
        if n not in good-kept:
            continue
        if prove(t,before[n])["status"]!="correct" or prove(t,after[n])["status"]!="wrong":
            raise ValueError("need a verified regression")
        at = divergent_position(left[n],right[n])
        if left[n][at][0]!=token or left[n][:at]!=right[n][:at]:
            raise ValueError("regression outside XOR projection")
        prefix = exp.encode(build,model,t.prompt)+[e[0] for e in left[n][:at]]
        if exp.encode(build,model,t.prompt+before[n]["line"]+"\n")[:len(prefix)+1]!=prefix+[token]:
            raise ValueError("unstable replay prefix")
        records[n] = [len(prefix),*prefix,token]
    if not records:
        raise ValueError("no replay anchors")
    return records


def fit(source,ending,out,model,build,audit=False,rejected=None):
    parent = prev.fit.reproduce(source,ending,model,build)
    data,count,evidence = payload(ending,model,build)
    extra = {}
    if rejected:
        extra = replay_lost(ending,rejected,model,build)
        data+=exp.lines(list(extra.values()))
        count+=len(extra)
    with tempfile.TemporaryDirectory() as tmp:
        p,c = Path(tmp)/"parent.slie",Path(tmp)/"child.slie"
        p.write_bytes(parent)
        log = subprocess.check_output([build/"slie-fit",model,c,"--refit-token","--dual-precision",
              "--parent",p,"--protect-last",str(count)],text=True,input=data,timeout=600)
        stats = dict(line.split("\t") for line in log.splitlines())
        child = c.read_bytes()
    token, = exp.encode(build,model," ^")
    component = validate(parent,child,token)
    if (stats["parent_id"]!=parent[-32:].hex() or stats["adapter_id"]!=child[-32:].hex()
            or int(stats["refit_token"])!=token or int(stats["targets"])!=2*len(evidence)
            or int(stats["protected_targets"])!=2*count
            or not 0<=float(stats["max_protected_logit_drift"])<=1e-5
            or not 0<=float(stats["training_nll"])<float(stats["initial_nll"])):
        raise ValueError("fit verification failed")
    record = dict(stats=stats,evidence=evidence,component=component)
    if extra:
        record["replayed"]=sorted(extra)
    if audit:
        if child!=(out/"child.slie").read_bytes() or data!=(out/"fit.txt").read_text() or read(out,"fit")!=record:
            raise ValueError("different refit")
    else:
        for name,blob in (("child.slie",child),("fit.txt",data.encode())):
            with (out/name).open("xb") as f:
                f.write(blob)
        exp.save(out/"fit.json",record)
    print(record,flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    for key in ("source","ending","out"):
        parser.add_argument(key,type=Path)
    parser.add_argument("--model",type=Path,default=Path("models/qwen.gguf"))
    parser.add_argument("--build",type=Path,default=Path("build"))
    parser.add_argument("--rejected",type=Path)
    parser.add_argument("--audit",action="store_true")
    fit(**vars(parser.parse_args()))
