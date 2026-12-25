"""Matched offline alignment trial. No deployment, retries or held-out training."""
import json
from pathlib import Path
import sys

from experiments.routing_compare import (BUDGET, BUILD, MODEL, ORIGINAL, PROFILE,
                                         canonical, prepare_panel, scores, sha, tokenize)
from experiments.paired_worker import FACTOR_BYTES
from slie_cpp.guard_audit import native_guard_gaps


def design(source):
    conflict = json.loads((source/"screen.json").read_bytes())
    if sha(source/"source.json") != conflict["source"] or sha(MODEL) != ORIGINAL:
        raise ValueError("source changed")
    r, = conflict["conflicts"]
    data = json.loads((source/"source.json").read_bytes())
    prompt, answer = data["cases"][r["index"]]
    if data["model"] != ORIGINAL or tokenize([prompt, prompt+answer]) != [r["x"], r["x"]+[r["target"]]]:
        raise ValueError("probe changed")
    registry = {"kestrel": "7", "magpie": "3"}
    train = [(f"print(catalog_bin('{key}'))\n# Output: ", v) for key,v in registry.items()]
    unseen = [(f"bird = '{key}'\nprint(catalog_bin(bird))\n# Output: ", v)
              for key,v in registry.items()]
    unseen.extend((f"print([catalog_bin('kestrel'), catalog_bin('magpie')][{i}])\n# Output: ", v)
                  for i,v in enumerate(registry.values()))
    spec, panel, tasks, guards, *_ = prepare_panel(train, unseen)
    rows = [dict(x=x, target=y[0], repair=True) for x,y in tasks]
    rows.extend(dict(x=x, target=y[0], repair=False, guard="profile") for x,y in guards)
    rows.append(dict(x=r["x"], target=r["target"], repair=False, guard="profile"))
    spec.update(arms=["ordinary","aligned"], rows=rows, probe=prompt, answer=answer,
                rival=r["rival"], registry=registry, source=conflict["source"],
                rule="One offline fit each. Require full answers on both keys and both transfer forms in both contexts, unchanged protected traces and all assessment and native gates. No promotion.")
    return spec, panel


def preflight(root, spec):
    import mlx.core as mx
    import numpy as np
    from slie_cpp.internal_debug import load_decoder, rank
    from slie_cpp.gradient_geometry import gather, margin_factors

    rows = [dict(row) for row in spec["rows"]]
    for serial in (False, True):
        base = scores(MODEL, [(r["x"], [r["target"]]) for r in rows], BUILD, serial=serial)
        if any((t != w) != row["repair"] for row, [(t,w,_)] in zip(rows,base,strict=True)):
            raise ValueError("unexpected parent")
    net, _ = load_decoder(MODEL,root,BUILD)
    masks, _ = rank(net,rows,{},BUDGET,factor_bytes=FACTOR_BYTES)
    leads = native_guard_gaps(MODEL,rows,BUILD)
    probe = rows[-1]
    if set(leads) != {len(rows)-1} or probe["winner"] != spec["rival"]:
        raise ValueError("unexpected disagreement")
    def gradient(row, rival=None):
        return gather(margin_factors(net,row,keys=tuple(masks),rival=rival), masks)

    others = np.stack([gradient(row) for row in rows])
    g = gradient(dict(x=probe["x"], target=probe["target"],repair=True),probe["winner"])
    d = g - others.T @ np.linalg.lstsq(others.T,g,rcond=None)[0]
    def gap(weights):
        z = net.logits(weights,probe["x"])
        return float((z[probe["target"]]-z[probe["winner"]]).item())
    before = gap({})
    lead = leads[len(rows)-1]
    if not before < 0 or not g @ d > 0:
        raise ValueError("no independent direction")
    d *= (lead-before)/(g@d)
    trial = {}
    off = 0
    for name,ids in masks.items():
        w = net.w[name]
        offset = mx.array(d[off:off+len(ids)].astype("f"))
        trial[name] = w.flatten().at[mx.array(ids.astype("i"))].add(offset).reshape(w.shape)
        off += len(ids)
    after = gap(trial)
    check = dict(before=before, native=lead, after=after, predicted=float(g@d),
                 max_linear_drift=float(np.max(abs(others@d))), norm=float(np.linalg.norm(d)),
                 mask={k:v.tolist() for k,v in masks.items()})
    (root/"direction.json").write_bytes(canonical(check))
    print({k:v for k,v in check.items() if k!="mask"},flush=True)
    if not after > 0 or check["max_linear_drift"] > 1e-7:
        raise ValueError("failed directional check")
    return check["mask"]


def run(root):
    import mlx.core as mx
    from slie_cpp.internal_debug import build_candidate, NoImprovement
    mx.set_default_device(mx.cpu)
    root.mkdir()
    spec, _ = design(root.parent/"explicit")
    (root/"design.json").write_bytes(canonical(spec))
    mask = preflight(root,spec)
    for arm in spec["arms"]:
        folder = root/arm
        try:
            build_candidate(MODEL,spec["rows"],folder,BUILD,protect_rivals=True,
                            profile_path=PROFILE,budget=BUDGET,factor_bytes=FACTOR_BYTES,
                            audit_conversion=True,restore_confidence=True,align_native=arm=="aligned")
            status = "exported"
        except NoImprovement:
            status = "no eligible edit"
        except RuntimeError as exc:
            if not str(exc).startswith("candidate failed native guard checks"):
                raise
            status = "native veto"
        if json.loads((folder/"selection.json").read_bytes())["mask"] != mask or sha(MODEL)!=ORIGINAL:
            raise ValueError("unmatched comparison")
        (folder/"status.json").write_bytes(canonical(status))
        print(arm,status,flush=True)


if __name__ == "__main__":
    run(Path(sys.argv[1]))
