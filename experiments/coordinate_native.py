"""Fixed-radius, one-shot native evaluation. No checkpoint or delta export."""
from pathlib import Path
import sys
import mlx.core as mx

from experiments.ancestor_trial import tokenize, HEADER
from experiments.window_source import MODEL, ORIGINAL, BUILD, canonical, sha
from experiments.coordinate_parent import plan
from slie_cpp.guard_audit import scores
from slie_cpp.projection_preview import encode
from slie_cpp.repair_feasibility import bounded_preview


def cases():
    rows = []
    registry = {"indigo":4,"saffron":9}
    reverse = {4:"indigo",9:"saffron"}
    for mode,header in (("plain",""),("header",HEADER)):
        def add(group,prompt,value):
            rows.append(dict(mode=mode,group=group,prompt=header+prompt,answer=str(value)+"\n"))
        for key,value in registry.items():
            if reverse[value]!=key:
                raise ValueError("unverified registry")
            add("direct",f">>> print(rack_no['{key}'])\n",value)
            add("transfer",f">>> print(rack_no.get('{key}'))\n",value)
            add("transfer",f">>> name = '{key}'\n>>> print(rack_no[name])\n",value)
        for group,a,b in (("planning",51,84),("retention",89,36),("retention",54,72)):
            for expr,value,expected in (
                (f"max({a}, {b})",max(a,b),sorted((a,b))[-1]),
                (f"min({a}, {b})",min(a,b),sorted((a,b))[0]),
                (f"[{a}, {b}][1]",[a,b][1],b)):
                if value!=expected:
                    raise ValueError("unverified retention answer")
                add(group,f">>> print(58)\n58\n>>> print({expr})\n",value)
    return rows


def partition(rows,seq):
    if len(rows)!=len(seq) or len({tuple(x) for x,_ in seq})!=len(seq):
        raise ValueError("overlap or missing case")
    direct,planning,independent = [],[],[]
    for r,pair in zip(rows,seq,strict=True):
        if r["group"]=="direct" and r["mode"]=="plain":
            direct.append(pair)
        elif r["group"]=="planning":
            planning.append(pair)
        else:
            independent.append(pair)
    if len(direct)!=2 or len(planning)!=6 or not independent:
        raise ValueError("incomplete panels")
    for x,y in direct+planning:
        for p,_ in independent:
            n = min(len(x),len(p))
            if x[:n]==p[:n]:
                raise ValueError("nested panels")
    return direct+planning


def proposals(root,spec):
    rows = spec["rows"]
    raw = tokenize([s for r in rows for s in (r["prompt"],r["prompt"]+r["answer"])])
    seq = []
    for x,full in zip(raw[::2],raw[1::2],strict=True):
        if full[:len(x)]!=x or len(full)==len(x):
            raise ValueError("boundary")
        seq.append((x,full[len(x):]))
    report,arms,_,geometry = plan(root,partition(rows,seq),spec["budget"])
    a,b,g,h,scale = geometry
    payloads = {"parent":None}
    info = dict(selection=report,guards=len(g),floors=len(a),arms={})
    for name,(mask,ids) in zip(("control","guarded"),arms,strict=True):
        if any(len(v)!=spec["budget"] for v in mask.values()) or len(ids)!=2*spec["budget"]:
            raise ValueError("budget drift")
        delta,stats = bounded_preview(a[:,ids],b,g[:,ids],scale[ids],spec["cap"])
        payloads[name] = encode({k:v.tolist() for k,v in mask.items()},delta)
        info["arms"][name] = stats
    return seq,info,payloads


def run(root):
    mx.set_default_device(mx.cpu)
    rows = cases()
    spec = dict(model=ORIGINAL,binary=sha(BUILD/"slie"),rows=rows,cap=2.,budget=1024,
                rule="One projection per mask on two plain opening tokens against top two rivals and "
                     "each other, +1.5 lead. Highest NLL token of each exact planning line and two "
                     "rival differences fixed. Common sensitivity metric. Scale to cap if necessary. "
                     "Score both CPU Q8 schedules through LF. No retries, export or deployment.")
    if sha(MODEL)!=ORIGINAL:
        raise ValueError("wrong parent")
    with (root/"design.json").open("xb") as f:
        f.write(canonical(spec))
    seq,info,payloads = proposals(root,spec)
    (root/"geometry.json").write_bytes(canonical(info))
    print(info,flush=True)
    for name,payload in payloads.items():
        for serial in (False,True):
            traces = scores(MODEL,seq,BUILD,serial=serial,preview=payload)
            if sha(MODEL)!=ORIGINAL or sha(BUILD/"slie")!=spec["binary"]:
                raise ValueError("changed source")
            mode = "serial" if serial else "batch"
            result = dict(design=sha(root/"design.json"),arm=name,schedule=mode,traces=traces)
            (root/f"{name}-{mode}.json").write_bytes(canonical(result))
            print(name,mode,flush=True)


if __name__=="__main__":
    run(Path(sys.argv[1]))
