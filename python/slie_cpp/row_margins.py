"""Predict first-token changes for isolated Q8 output edits on planning inputs."""
import numpy as np

from .row_learning import BLOCK, decode


class GuardChange(ArithmeticError):
    """A quantized output proposal displaces a protected token."""


def activation_q8(features):
    """Reproduce Q8_0 activation scaling before estimating dot products."""
    x = np.asarray(features, dtype=np.float32)
    if x.ndim != 2 or not x.size or x.shape[1] % 32 or not np.isfinite(x).all():
        raise ValueError("invalid activation rows")
    blocks = x.reshape(len(x), -1, 32)
    scale = np.max(np.abs(blocks),axis=-1,keepdims=True) / np.float32(127)
    inverse = np.divide(1,scale,out=np.zeros_like(scale),where=scale!=0)
    rounded = np.rint(blocks * inverse).clip(-127,127)
    result = rounded * scale.astype(np.float16).astype(np.float32)
    if not np.isfinite(result).all():
        raise ValueError("unrepresentable Q8 activation")
    return result.reshape(x.shape)


def project(features, blocks, selected, chunk=4096):
    """Stream the vocabulary once. Keep selected scores and the best fixed rival."""
    x = activation_q8(features)
    if (blocks.dtype != BLOCK or blocks.ndim != 2 or blocks.shape[1]*32 != x.shape[1]
            or type(chunk) is not int or chunk < 1 or not selected
            or any(type(i) is not int or not 0 <= i < len(blocks) for i in selected)
            or list(selected) != sorted(set(selected)) or len(selected) >= len(blocks)):
        raise ValueError("invalid output projection")
    fixed = np.full(len(x), -np.inf)
    ids = np.zeros(len(x),dtype=np.int64)
    index = np.arange(len(x))
    for start in range(0,len(blocks),chunk):
        logits = x @ decode(blocks[start:start+chunk]).T
        if not np.isfinite(logits).all():
            raise ValueError("invalid logits")
        for i in selected:
            if start <= i < start + logits.shape[1]:
                logits[:,i-start] = -np.inf
        local = logits.argmax(axis=1)
        top = logits[index,local]
        update = top > fixed
        fixed[update] = top[update]
        ids[update] = start + local[update]
    return x, ids, fixed


def margins(fixed_ids, fixed, selected, before, after):
    """Return the signed lead of each parent winner over its strongest edited rival.

    A fixed winner only needs to beat movable rows. A movable winner must also
    beat the best fixed row. Ties use the lowest vocabulary index.
    """
    fixed_ids, fixed = np.asarray(fixed_ids), np.asarray(fixed)
    a,b = (np.asarray(v,dtype=float) for v in (before,after))
    if (fixed.ndim!=1 or not fixed.size or fixed.shape!=fixed_ids.shape
            or not np.issubdtype(fixed_ids.dtype, np.integer) or (fixed_ids<0).any()
            or not selected or any(type(i) is not int or i<0 for i in selected)
            or len(set(selected))!=len(selected) or set(selected).intersection(fixed_ids)
            or a.shape!=b.shape or a.shape!=(len(fixed),len(selected))
            or not all(np.isfinite(v).all() for v in (fixed,a,b))):
        raise ValueError("misaligned margin evidence")
    ids = np.column_stack((fixed_ids,np.broadcast_to(selected,a.shape)))
    previous, current = (np.column_stack((fixed,v)) for v in (a,b))
    def winner(scores):
        return np.where(scores==scores.max(axis=1,keepdims=True),ids,np.iinfo(np.int64).max).min(axis=1)
    prior, proposed = winner(previous), winner(current)
    same = ids == prior[:,None]
    def lead(scores):
        return scores[same] - np.where(same,-np.inf,scores).max(axis=1)
    return prior, proposed, lead(previous), lead(current)


def check_guards(features, blocks, selected, proposal, expected):
    """Stop before export on a protected flip or mismatched parent prediction."""
    if (len(expected) != len(features) or any(type(t) is not int or not 0 <= t < len(blocks)
                                              for t in expected)
            or proposal.dtype != BLOCK or proposal.shape != (len(selected), blocks.shape[1])):
        raise ValueError("unbound protected output decisions")
    x, ids, fixed = project(features, blocks, selected)
    prior, proposed, _, lead = margins(ids, fixed, selected,
        x @ decode(blocks[list(selected)]).T, x @ decode(proposal).T)
    if not np.array_equal(prior, expected):
        raise ArithmeticError("protected parent prediction disagrees with native evidence")
    if not np.array_equal(prior, proposed):
        raise GuardChange("predicted protected Q8 winner change")
    return float(lead.min())
