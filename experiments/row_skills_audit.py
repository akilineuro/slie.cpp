"""Independent byte and score accounting for each saved local stage."""
import json
from slie_cpp import Engine
from slie_cpp.evaluation.engine import sha
from experiments.row_skills import ROOT, STAGES, read, panel
from pathlib import Path


def verify_bytes(parent,child,ids):
    with Engine(parent) as engine:
        layout = engine.model_layout()
    tensor = layout.tensors[layout.output_tensor]
    if (tensor.dtype!="Q8_0" or layout.tied_output or tensor.bytes%layout.vocab
            or ids!=sorted(set(ids)) or not 0<=min(ids)<=max(ids)<layout.vocab):
        raise ValueError("unexpected row layout")
    stride = tensor.bytes//layout.vocab
    changed = []
    with parent.open("rb") as a, child.open("rb") as b:
        def same(stop):
            while a.tell()<stop:
                n = min(stop-a.tell(),2**20)
                first = a.read(n)
                if len(first)!=n or first!=b.read(n):
                    raise ValueError("unauthorized byte difference")
        for idx in ids:
            same(tensor.offset+idx*stride)
            if a.read(stride)!=b.read(stride):
                changed.append(idx)
        same(parent.stat().st_size)
        if b.read(1) or not changed:
            raise ValueError("size change or empty update")
    return dict(changed=changed,bytes_per_row=stride,size=child.stat().st_size)


def audit():
    policy = read("policy")
    if sha(ROOT/"design.json")!=policy["design"] or sha(ROOT/"train.json")!=policy["train"]:
        raise ValueError("changed panel or training decisions")
    files = {s:ROOT/(s+".gguf") for s in STAGES}
    files["original"]=panel.MODEL
    result = {}
    for stage,path in files.items():
        data = read(stage)
        if data["model"]!=sha(path) or data["design"]!=policy["design"]:
            raise ValueError("scores do not match checkpoint")
        if stage=="original":
            if data["model"]!=panel.ORIGINAL:
                raise ValueError("original changed")
            continue
        source = "original" if stage=="A" else "A"
        fit = read(stage+"-fit")
        intended = sorted({t for _,y in read("train")["A" if stage=="A" else "B"] for t in y})
        if (fit["parent"]!=read(source)["model"] or fit["model"]!=data["model"]
                or fit["training"]!=policy["train"] or fit["rows"]!=intended
                or fit["implementation"]!=sha(Path("python/slie_cpp/row_learning.py"))):
            raise ValueError("lineage mismatch")
        result[stage] = verify_bytes(files[source],path,intended)
    changes = read("comparison")
    for stage in STAGES[1:]:
        loss = {}
        for mode in ("plain","cached"):
            old = read("original")[mode]
            parent = read("A")[mode]
            after = read(stage)[mode]
            compared = changes["original-"+stage][mode]
            lost = {}
            for key,prompts in read("design")["panels"].items():
                if len(prompts)!=len(after[key]):
                    raise ValueError("incomplete panel")
                for i,(_,expected) in enumerate(prompts):
                    row = after[key][i]
                    if row[1] and (not row[0] or bytes.fromhex(row[2])!=expected.encode()):
                        raise ValueError("invalid success")
                lost[key] = [i for i,r in enumerate(after[key])
                             if not r[1] and (old[key][i][1] or parent[key][i][1])]
                if len([r for r in after[key] if r[1]])!=compared[key]["exact"]["to"]:
                    raise ValueError("bad score count")
            loss[mode] = dict(lost_against_either=lost,
                              calibration_changes=len(compared["calibration_changed"]))
        result[stage]["review"] = loss
    return result


if __name__=="__main__":
    panel.save(ROOT/"audit.json",audit())
