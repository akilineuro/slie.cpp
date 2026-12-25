"""Frozen direct feasibility preview on synthetic queue priorities. No export."""
import json
from pathlib import Path
from random import Random
import sys

from experiments.alignment_trial import (BUILD, MODEL, ORIGINAL, BUDGET, FACTOR_BYTES, PROFILE,
    canonical, prepare_panel, native_guard_gaps, sha, scores, tokenize)


def samples():
    rng = Random(8019)
    for _ in range(512):
        word = ''.join(rng.choices("ab", k=9))
        yield f"print('{word}'.count('a'))\n# Output: ", str(word.count("a"))


def design(source):
    record = json.loads((source/"screen.json").read_bytes())
    cases = list(dict.fromkeys(samples()))
    if (sha(MODEL) != ORIGINAL or sha(source/"source.json") != record["source"]
            or canonical(cases) != canonical(json.loads((source/"source.json").read_bytes())["cases"])):
        raise ValueError("changed source")
    r, = record["conflicts"]
    prompt, answer = cases[r["index"]]
    if tokenize([prompt,prompt+answer]) != [r["x"],r["x"]+[r["target"]]]:
        raise ValueError("wrong probe")
    priority = {"atlas":"8","zephyr":"2"}
    tasks = [(f"print(priority['{k}'])\n# Output: ",v) for k,v in priority.items()]
    transfer = [(f"job = '{k}'\nprint(priority[job])\n# Output: ",v) for k,v in priority.items()]
    transfer.extend((f"print({op}(priority.values()))\n# Output: ",fn(priority.values()))
                    for op,fn in (("min",min),("max",max)))
    spec,panel,train,controls,*_ = prepare_panel(tasks,transfer)
    rows = [dict(x=x,target=y[0],repair=True) for x,y in train]
    rows.extend(dict(x=x,target=y[0],repair=False,guard="profile") for x,y in controls)
    rows.append(dict(x=r["x"],target=r["target"],repair=False,guard="profile"))
    spec.update(arms=["aligned"],rule="One preview. Require all repairs and existing protection checks at the selected step. No promotion.",
                rows=rows,probe=prompt,answer=answer,rival=r["rival"],source=record["source"],priority=priority)
    return spec,panel


def preview(root):
    import mlx.core as mx
    from slie_cpp.internal_debug import load_decoder, rank, fit
    from slie_cpp.profile import SensitivityProfile
    mx.set_default_device(mx.cpu)
    root.mkdir()
    spec,_ = design(root.parent/"probe")
    (root/"design.json").write_bytes(canonical(spec))
    rows = [dict(row) for row in spec["rows"]]
    for serial in (False,True):
        baseline = scores(MODEL,[(r["x"],[r["target"]]) for r in rows],BUILD,serial=serial)
        if any((a!=b)!=row["repair"] for row,[(a,b,_)] in zip(rows,baseline,strict=True)):
            raise ValueError("parent mismatch")
    net,_ = load_decoder(MODEL,root,BUILD)
    profile = SensitivityProfile.load(PROFILE, ORIGINAL, {k:v.shape for k,v in net.candidates.items()})
    masks,_ = rank(net,rows,{},BUDGET,factor_bytes=FACTOR_BYTES)
    leads = native_guard_gaps(MODEL,rows,BUILD)
    if set(leads)!={len(rows)-1} or rows[-1]["winner"]!=spec["rival"]:
        raise ValueError("unexpected native conflict")
    selected = {k:v.tolist() for k,v in masks.items()}
    (root/"selection.json").write_bytes(canonical(dict(rows=rows,mask=selected,lead=leads[len(rows)-1])))
    result = fit(net,rows,selected,None,profile=profile,protect_rivals=True,
                 native_gaps=leads,restore_confidence=True,complete_preview=True)
    if sha(MODEL)!=ORIGINAL:
        raise ValueError("parent changed")
    (root/"report.json").write_bytes(canonical(result))
    print({k:v for k,v in result.items() if k!="history"})


if __name__=="__main__":
    preview(Path(sys.argv[1]))
