"""Frozen public Python comparison. Single attempt per arm, no approval path."""
from dataclasses import replace
from functools import partial
from pathlib import Path
import sys
import time
from experiments.field_worker import (
    MODEL, ORIGINAL, BUILD, HEADER, FACTOR_BYTES, FieldWorker, prepare_panel,
    Calibration, Continuation, PlanningBank, VerifiedPlanning, LineEvidence,
    run_arm, canonical, sha, tokenize, scores, read,
)


def examples():
    def task(value, needle, indirect=False):
        n = value.count(needle)
        # Independent left-to-right non-overlapping scan.
        offset = hits = 0
        while offset < len(value):
            match = value.startswith(needle, offset)
            hits += match
            offset += len(needle) if match else 1
        if hits != n:
            raise ValueError("wrong count")
        source = (f">>> word = {value!r}\n>>> print(word.count({needle!r}))\n"
                  if indirect else f">>> print({value!r}.count({needle!r}))\n")
        return source, str(n)

    train = [task(v, "az") for v in ("aztaz", "aztazaz")]
    unseen = [task(v, needle, indirect) for needle, values, indirect in (
        ("op", ("opqop", "opqopop"), False),
        ("ru", ("ruxru", "ruxruru"), True)) for v in values]
    planning, retention = [], []
    for i,(a,b) in enumerate(((47,83),(92,36),(28,75),(91,56),(64,27),(39,85))):
        for label, expr, y, check in (
            ("minimum", f"min({a}, {b})", min(a,b), sorted((a,b))[0]),
            ("maximum", f"max({a}, {b})", max(a,b), sorted((a,b))[-1]),
            ("lookup", f"[{a}, {b}][{i%2}]", [a,b][i%2], b if i%2 else a)):
            if y != check:
                raise ValueError("invalid planning reference")
            prompt = f">>> print(81)\n81\n>>> print({expr})\n"
            if i < 4:
                planning.append((label, prompt, str(y)))
            else:
                retention.append(("python", prompt, str(y)))
    return train, unseen, planning, retention


def setup(dataset=examples):
    training, unseen, planning, retention = dataset()
    spec, panel, _, _, _, _, independent = prepare_panel(training, unseen, extra_retention=retention)
    if len(training) != 2 or not unseen or len(unseen)%2:
        raise ValueError("expected matched transfer pairs")
    start = len(panel.targets)-len(unseen)
    pairs = ((0,1),) + tuple((i,i+1) for i in range(start,len(panel.targets),2))
    panel = replace(panel, assignment_pairs=pairs)
    cal = Calibration(MODEL, tuple(p for _,p,_ in planning), HEADER, continuation=Continuation(6,"line"))
    enc = cal.encode(MODEL, BUILD)
    for k in ("profile","policy"):
        del spec[k]
    spec.update(arms=["risk","complete"], planning=planning, manifest=panel.manifest.hex(),
                inputs=cal.input_id(enc), paired_budget=6, cap=32, factor_bytes=FACTOR_BYTES,
                guards=[(">>> print(7)\n7\n>>> print(1)\n","1")],
                rule="One fit each. Same verified responses including single-context successes. "
                     "Require exact repairs and transfer in both contexts, zero prior losses and "
                     "all worker gates. No release, retries or assessment-driven tuning.")
    return spec, panel, independent, cal, enc[1:1+len(planning)]


def run(root, protocol=setup):
    import mlx.core as mx
    from slie_cpp.internal_debug import load_decoder
    from slie_cpp.profile import SensitivityProfile, observe
    mx.set_default_device(mx.cpu)
    spec, panel, independent, cal, prefixes = protocol()
    if sha(MODEL) != ORIGINAL:
        raise ValueError("changed model")
    root.mkdir()
    (root/"protocol.json").write_bytes(canonical(spec))
    tasks = spec["groups"]["repair"] + spec["guards"]
    raw = tokenize([s for p,y in tasks for s in (p,p+y+"\n")])
    seq = []
    for x, full in zip(raw[::2],raw[1::2],strict=True):
        if full[:len(x)] != x or len(full) != len(x)+2:
            raise ValueError("unexpected boundary")
        seq.append((x,full[len(x):]))
    roles = [[all(t == w for t,w,_ in row) for row in scores(MODEL,seq,BUILD,serial=serial)]
             for serial in (True,False)]
    print("parent roles",roles,flush=True)
    if roles[0] != roles[1] or not roles[0][-1] or all(roles[0]):
        raise ValueError("unusable training roles")
    repairs = [row for row,ok in zip(seq,roles[0],strict=True) if not ok]
    replay = [row for row,ok in zip(seq,roles[0],strict=True) if ok]
    profile = root/"profile.npz"
    net,cfg = load_decoder(MODEL,root,BUILD)
    prof = SensitivityProfile(ORIGINAL,{k:v.shape for k,v in net.candidates.items()})
    for x in prefixes:
        prof.add(observe(net,list(x),int(cfg["context_length"])),tokens=x)
    prof.save(profile)
    del net
    bank = PlanningBank("synthetic",ORIGINAL,sha(profile),prefixes,spec["paired_budget"],
                        time.time()+3600,True,6,True)
    policy = VerifiedPlanning(bank,1,cal,spec["inputs"],tuple(r[0] for r in spec["planning"]),
                              tuple(LineEvidence(y.encode(), y.encode(), True) for _,_,y in spec["planning"]),
                              (("minimum",1),),paired_contexts=True,require_all_fields=True)
    reserved = (panel.encoded[1:] + independent.encode(MODEL,BUILD)[1:] +
                tuple(tuple(x+y[:j]) for x,y in seq for j in range(len(y))))
    sized, sizing = policy.cover_single_contexts(MODEL,profile,BUILD,lambda:True,reserved=reserved,
                                               scope=bank.scope,generation=1,max_decisions=spec["cap"])
    (root/"sizing.json").write_bytes(canonical(sizing))
    print("sizing",sizing,flush=True)
    if not sized:
        return
    policies = dict(risk=sized,complete=replace(sized,complete_decision_cap=spec["cap"]))
    spec.update(profile=bank.profile,policies={k:p.input_id() for k,p in policies.items()},
                repairs=repairs,replay=replay)
    (root/"design.json").write_bytes(canonical(spec))
    for arm in spec["arms"]:
        rule = policies[arm]
        run_arm(root,arm,spec,panel,repairs,replay,rule.bank,rule,independent,
                worker_type=partial(FieldWorker,cpu_fit=spec.get("cpu_fit",False)),verify=True,profile=profile)


if __name__ == "__main__":
    run(Path(sys.argv[1]))
