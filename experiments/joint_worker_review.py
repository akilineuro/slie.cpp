"""Verify a closed worker attempt, including original gradient independence."""
from pathlib import Path
from experiments.guard_comparison import MODEL, ORIGINAL, BUILD, canonical, read, sha
from experiments.guard_comparison_review import review_arms, membership
from experiments.joint_worker import setup, cpu_setup
from slie_cpp.sequence_targets import answer, pieces
from slie_cpp.step_rejection import summarize, restoration_summary

PIN = "1656a6a8cdcca212dca02805420e39544ee8d7fb12da253cd17419e216bd7ea9"


CPU_PIN = "dc90eeeef72c6fa6966449ac0c0c1381b77c7f22e80dc8fc1b161923abde9352"


def proposal_counts(history, rows):
    """Aggregate per-proposal conditions independently of the first failed gate."""
    profile = [i for i,r in enumerate(rows) if r.get("guard")=="profile"]
    repairs = [i for i,r in enumerate(rows) if r["repair"]]
    if not profile or not repairs:
        raise ValueError("missing worker roles")
    baseline = history[0]["margins"]
    result = []
    for step in history[1:]:
        margins = step["margins"]
        decline = [baseline[i]-margins[i] for i in profile if baseline[i]>margins[i]]
        result.append(dict(step=step["step"], minimum_repair=min(margins[i] for i in repairs),
                           profile_below=len(decline), shortfall=sum(decline),
                           lost=sum(g["lost"] for g in step["protection"].values()),
                           protected=step["eligible"], native="native_preflight" in step,
                           selectable=step["selectable"]))
    return result


def gradient_evidence(root, rows, mask, initial, *, measure_binding=False):
    import mlx.core as mx
    import numpy as np
    from slie_cpp.internal_debug import load_decoder
    # Reproduce the fitter on the same default device. Ranking has a separate
    # CPU stream and can differ numerically from the fitting graph.
    net,_ = load_decoder(MODEL,root,BUILD)
    indices = {k:mx.array(v,dtype=mx.int32) for k,v in mask.items()}
    origin = {k:net.w[k].flatten().at[ix].add(mx.zeros(ix.shape)).reshape(net.w[k].shape)
              for k,ix in indices.items()}
    mx.eval(origin)
    directions = []
    for i,row in enumerate(rows):
        if not row["repair"]:
            continue
        def objective(weights):
            return net.margin(weights,row), None
        (margin,_), grad = mx.value_and_grad(objective)(origin)
        vector = mx.concatenate([grad[k].flatten()[ix] for k,ix in indices.items()])
        mx.eval(margin,vector)
        if not np.isclose(float(margin.item()),initial[i],rtol=1e-5,atol=1e-5):
            raise ValueError("parent margin changed")
        directions.append(np.asarray(vector).astype(float))
    matrix = np.stack(directions)
    norms = np.linalg.norm(matrix, axis=1)
    if len(matrix) < 2 or not np.isfinite(norms).all() or np.any(norms == 0):
        raise ValueError("missing distinct repair directions")
    unit = matrix/norms[:,None]
    result = dict(device=str(mx.default_device()),count=len(matrix), independent_rank=int(np.linalg.matrix_rank(unit,tol=1e-5)),
                cosine=(unit @ unit.T).tolist(), coordinates=matrix.shape[1])
    if measure_binding:
        from experiments.binding_evidence import binding
        result["sensitivity"] = binding(net, origin, mask, rows)
    return result


def run(root, cpu_trial=False, *, recovery=False):
    from contextlib import nullcontext
    import mlx.core as mx
    protocol,pin = (cpu_setup,CPU_PIN) if cpu_trial else (setup,PIN)
    if recovery:
        from functools import partial
        from experiments.recovery_worker import setup as recovery_setup
        protocol = partial(recovery_setup, root / "source")
        cpu_trial = True
        pin = "040b042e60526cb6a5983146be08036e1e38daaf551a22f9032fa6a3c476067e"
    reports, inputs, histories, _, roots, expected = review_arms(root,protocol,pin)
    folder = root/"complete"
    rows, history = inputs["complete"], histories["complete"]
    report = reports["complete"]
    coverage = read(folder/"worker.json")["coverage"]
    groups = membership(rows, roots)
    if not coverage["passed"] or len(groups) != read(root/"sizing.json")["required"]:
        raise ValueError("incomplete selection")
    table = pieces(MODEL, BUILD, {r["target"] for r in rows})
    for key, records in groups.items():
        ids = []
        for x,token,_ in records:
            if x != roots[key] + tuple(ids):
                raise ValueError("broken chain")
            ids.append(token)
        if answer(ids,table,"line") != expected[key]:
            raise ValueError("incorrect protected target")
    complete = coverage["complete_responses"]
    for mode,stats in complete["contexts"].items():
        subset = [v for (tag,_),v in groups.items() if mode == tag]
        if len(subset)!=stats["responses"] or sum(map(len,subset))!=stats["decisions"]:
            raise ValueError("response membership drift")
    masks = read(folder/"selection.json")["mask"]
    with mx.stream(mx.cpu) if cpu_trial else nullcontext():
        gradients = gradient_evidence(root,rows,masks,history[0]["margins"],measure_binding=recovery)
    report.update(planning=complete, steps=summarize(history,rows),
                  restoration=restoration_summary(history,rows), gradients=gradients,
                  proposals=proposal_counts(history,rows))
    if recovery:
        from slie_cpp.recovery_evidence import recovery_summary
        report["recovery"] = recovery_summary(history, rows)
    if sha(MODEL)!=ORIGINAL:
        raise ValueError("model drift")
    (root/"summary.json").write_bytes(canonical(report))
    print(report)


if __name__=="__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root",type=Path)
    trials = parser.add_mutually_exclusive_group()
    trials.add_argument("--cpu-trial",action="store_true")
    trials.add_argument("--recovery",action="store_true")
    args = parser.parse_args()
    run(args.root,args.cpu_trial,recovery=args.recovery)
