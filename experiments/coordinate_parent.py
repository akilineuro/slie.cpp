"""One original-Qwen geometry comparison on new synthetic planning inputs only."""
from pathlib import Path
import sys
import mlx.core as mx
import numpy as np

from experiments.ancestor_trial import tokenize, HEADER
from experiments.window_source import MODEL, ORIGINAL, BUILD, canonical, sha
from slie_cpp.guard_audit import scores
from slie_cpp.internal_debug import load_decoder, rank, competitor_pairs
from slie_cpp.profile import SensitivityProfile, observe
from slie_cpp.planner import UpdatePlan
from slie_cpp.coordinate_selection import select_coordinates
from slie_cpp.repair_feasibility import minimum_radius


def cases():
    registry = {"tulip":3, "zinnia":7}
    requests = [(f">>> print(bay_id['{name}'])\n",str(code)) for name,code in registry.items()]
    for prefix in ("",HEADER):
        for expr,value in (("max(42, 65)",65),("min(92, 48)",48),("[75, 28][0]",75)):
            requests.append((prefix+f">>> print(87)\n87\n>>> print({expr})\n",str(value)))
    return requests


def run(root):
    mx.set_default_device(mx.cpu)
    if sha(MODEL)!=ORIGINAL:
        raise ValueError("wrong checkpoint")
    pairs = cases()
    raw = tokenize([s for x,y in pairs for s in (x,x+y+"\n")])
    seq = []
    for x,y in zip(raw[::2],raw[1::2],strict=True):
        if y[:len(x)]!=x:
            raise ValueError("token boundary")
        seq.append((x,y[len(x):]))
    design = dict(model=ORIGINAL,pairs=pairs,budget=1024,
                  rule="Two opening repairs against top two alternatives and each other. "
                       "Guard the highest-loss position of every parent-exact line in the remaining six prompts "
                       "and two competitor preferences per guard. Zero guard change. Pool one additional budget "
                       "of largest combined repair energies per matrix. Fixed baseline sensitivity reference. "
                       "No optimizer or candidate generation.")
    with (root/"parent-design.json").open("xb") as f:
        f.write(canonical(design))
    report,arms,profile,geometry = plan(root,seq,design["budget"])
    (masks,old),(chosen,ids) = arms
    a,b,g,h,scale = geometry
    own_scale = UpdatePlan(profile,chosen).scale
    report.update(matrices=list(masks),guards=len(g),repair_floors=len(b),pool=len(scale),
                  count=len(ids),replaced=len(set(ids)-set(old)),
                  rescaled=minimum_radius(a[:,ids],b,g[:,ids],h,own_scale))
    if sha(MODEL)!=ORIGINAL:
        raise ValueError("changed checkpoint")
    (root/"parent-result.json").write_bytes(canonical(report))
    print(report)


def plan(root,seq,budget):
    base = scores(MODEL,seq,BUILD)
    serial = scores(MODEL,seq,BUILD,serial=True)
    rows = []
    for i,((x,y),trace,check) in enumerate(zip(seq,base,serial,strict=True)):
        if [t[:2] for t in trace]!=[t[:2] for t in check]:
            raise ValueError("unstable winner")
        if i<2:
            if trace[0][0]==trace[0][1]:
                raise ValueError("missing repair")
            rows.append(dict(x=x,target=y[0],repair=True))
        elif all(t==w for t,w,_ in trace):
            j = max(range(len(trace)),key=lambda k:trace[k][2])
            rows.append(dict(x=x+y[:j],target=y[j],repair=False,guard="profile"))
    if len(rows)<4:
        raise ValueError("insufficient controls")
    net,cfg = load_decoder(MODEL,root,BUILD)
    profile = SensitivityProfile(ORIGINAL,{k:v.shape for k,v in net.candidates.items()})
    for row in rows[2:]:
        profile.add(observe(net,row["x"],int(cfg["context_length"])),tokens=row["x"])
    masks,_ = rank(net,rows,budget=budget,factor_bytes=128*1024**2)
    print("selected",list(masks),len(rows),flush=True)
    weights = {k:net.w[k] for k in masks}
    def contrast(r,i,j):
        def fn(w):
            z = net.logits(w,r["x"])
            return z[i]-z[j]
        return fn
    funcs,locks = [],[]
    for i,r in enumerate(rows):
        z = net.logits({},r["x"])
        t = r["target"]
        if r["repair"]:
            top = np.argsort(-np.asarray(z),kind="stable")[:3]
            rivals = [int(v) for v in top if v!=t][:2]
            for rival in dict.fromkeys([*rivals,rows[1-i]["target"]]):
                funcs.append(contrast(r,t,rival))
        else:
            locks.append(lambda w,r=r: net.margin(w,r))
            for left,right in competitor_pairs(z,t):
                locks.append(contrast(r,left,right))
    energies = {k:mx.zeros_like(w) for k,w in weights.items()}
    for fn in funcs:
        grad = mx.grad(fn)(weights)
        energies = {k:e+grad[k]**2 for k,e in energies.items()}
        mx.eval(energies)
    pool,blocks,old = {},[],[]
    for j,(k,ids) in enumerate(masks.items()):
        values = np.asarray(energies[k]).ravel().copy()
        values[ids] = -np.inf
        extra = np.argpartition(-values,len(ids))[:len(ids)]
        pool[k] = np.r_[ids,np.sort(extra)]
        old.extend(range(len(blocks),len(blocks)+len(ids)))
        blocks.extend([j]*len(pool[k]))
    indices = {k:mx.array(v,dtype=mx.int32) for k,v in pool.items()}
    def evaluate(fn):
        value,grad = mx.value_and_grad(fn)(weights)
        flat = mx.concatenate([grad[k].flatten()[v] for k,v in indices.items()])
        mx.eval(value,flat)
        return value.item(),np.asarray(flat).astype(float)
    margins,jac = zip(*(evaluate(fn) for fn in funcs))
    a,b = np.array(jac),1.5-np.array(margins)
    g = np.array([evaluate(fn)[1] for fn in locks])
    h = np.zeros(len(g))
    scale = 1/np.sqrt(1+np.minimum(UpdatePlan(profile,pool).risk/UpdatePlan(profile,masks).reference,99))
    ids,report = select_coordinates(a,b,g,h,scale,blocks,old)
    chosen = {k:pool[k][ids[np.array(blocks)[ids]==j]-sum(len(pool[t]) for t in list(pool)[:j])]
              for j,k in enumerate(pool)}
    return report,((masks,old),(chosen,ids)),profile,(a,b,g,h,scale)


if __name__=="__main__":
    run(Path(sys.argv[1]))
