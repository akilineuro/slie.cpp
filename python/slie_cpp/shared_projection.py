"""One shared internal matrix step using public planning activations only."""
import numpy as np
from .isolation import basis, remove_shared
from .active_projection import minimum_step


def solve(gradients, bounds, protected):
    """Keep the selected linear map unchanged on the captured input span."""
    jac = np.asarray(gradients,dtype=float)
    anchors = np.asarray(protected,dtype=float)
    if (jac.ndim != 3 or not jac.size or anchors.ndim != 2
            or jac.shape[-1] != anchors.shape[-1] or not np.isfinite(jac).all()):
        raise ValueError("invalid internal projection inputs")
    q = basis(anchors)
    free = remove_shared(jac.reshape(-1,jac.shape[-1]), q).reshape(len(jac),-1)
    delta, evidence = minimum_step(free,bounds)
    update = delta.reshape(jac.shape[1:]).astype("<f4")
    if not np.isfinite(update).all() or not np.any(update):
        raise ArithmeticError("empty or nonfinite internal step")
    leak = float(np.max(np.abs(anchors @ update.T)))
    slack = jac.reshape(len(jac),-1) @ update.ravel() - bounds
    if not np.isfinite(leak) or leak > 1e-5 or not np.all(slack >= -1e-5):
        raise ArithmeticError("stored step misses protected span or constraints")
    evidence.update(input_rank=len(q),protected_positions=len(anchors),maximum_drift=leak,
                    stored_clearance=float(slack.min()),norm=float(np.linalg.norm(update)))
    return update, evidence


def proposals(net, key, sequences, guards, *, lead=2.0):
    """Return one matrix delta, with no runtime offsets, prompts or activation donors."""
    import mlx.core as mx

    if (not net.analysis or key not in net.candidates or not sequences or not guards
            or not np.isfinite(lead) or lead <= 0):
        raise ValueError("requires a bound internal projection and public decisions")
    node, = [n for n in net.graph.nodes if n.family and n.tensors[0]==key]
    source, = node.inputs
    base = net.w[key]
    anchors = []
    def observe(n,x):
        if n.name==source:
            anchors.append(np.asarray(x[0]))
    for prompt in guards:
        net.logits({},prompt,observe)
    if len(anchors)!=len(guards):
        raise ValueError("missing protection evidence")
    jac, rhs = [], []
    seen = set()
    for prompt,target,alternatives in sequences:
        if tuple(prompt) in seen:
            raise ValueError("duplicate training decision")
        seen.add(tuple(prompt))
        original = np.asarray(net.logits({},prompt))
        if (not np.isfinite(original).all() or
                any(type(t) is not int or not 0<=t<len(original) for t in (target,*alternatives))
                or target in alternatives):
            raise ValueError("invalid alternatives")
        top = int(np.argmax(np.where(np.arange(len(original))==target,-np.inf,original)))
        for rival in sorted({top,*alternatives}):
            def gap(matrix):
                logits = net.logits({key:matrix},prompt)
                return logits[target]-logits[rival]
            value,gradient = mx.value_and_grad(gap)(base)
            mx.eval(value,gradient)
            jac.append(np.asarray(gradient))
            rhs.append(lead-float(value.item()))
    delta, evidence = solve(jac,rhs,np.concatenate(anchors))
    realized = (np.asarray(base)+delta)-np.asarray(base)
    drift = float(np.max(np.abs(np.concatenate(anchors) @ realized.T)))
    if not np.isfinite(drift) or drift>1e-5:
        raise ArithmeticError("rounded update exceeds protected input tolerance")
    evidence.update(rounded_drift=drift,decisions=len(sequences))
    return delta,evidence
