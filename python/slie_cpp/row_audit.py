"""Verify the scope and zero-update behavior of a separate Q8_0 output projection."""
import math
import struct

from .evaluation.engine import sha

_BLOCK = struct.Struct("<e32b")


def _canonical(row):
    # The row writer takes absmax/127, rounds the scale to float16 and
    # rounds each quotient to the nearest integer. Require exact fixed points.
    for scale,*values in _BLOCK.iter_unpack(row):
        peak = max(map(abs,values))
        if not math.isfinite(scale) or math.copysign(1.,scale)<0:
            return False
        if peak != (127 if scale else 0):
            return False
    return True


def verify_intervals(parent, child, offset, stride, ids):
    """Stream a comparison, allowing differences only in requested complete rows."""
    if (type(offset) is not int or offset<0 or type(stride) is not int
            or stride<=0 or stride%_BLOCK.size or not ids
            or any(type(i) is not int or i<0 for i in ids) or ids!=sorted(set(ids))):
        raise ValueError("invalid row selection")
    size = parent.stat().st_size
    if child.stat().st_size!=size or offset+(ids[-1]+1)*stride>size:
        raise ValueError("invalid output interval")
    changed = []
    with parent.open("rb") as a,child.open("rb") as b:
        def same(stop):
            while a.tell()<stop:
                n = min(stop-a.tell(),1<<20)
                left = a.read(n)
                if len(left)!=n or left!=b.read(n):
                    raise ValueError("change outside selected rows")
        for i in ids:
            same(offset+i*stride)
            left,right = a.read(stride),b.read(stride)
            if (len(left)!=stride or len(right)!=stride or
                    not _canonical(left) or not _canonical(right)):
                raise ValueError("noncanonical Q8 row")
            if left!=right:
                changed.append(i)
        same(size)
        if not changed or a.read(1) or b.read(1):
            raise ValueError("empty edit or size drift")
    return dict(changed=changed,bytes_per_row=stride,size=size)


def verify_export(parent, child, parent_id, child_id, targets):
    """Derive allowed rows from approved training tokens rather than fit metadata."""
    from slie_cpp import Engine
    if sha(parent)!=parent_id or sha(child)!=child_id:
        raise ValueError("wrong checkpoint")
    with Engine(parent) as engine:
        layout = engine.model_layout()
    tensor = layout.tensors[layout.output_tensor]
    targets = tuple(targets)
    ids = sorted(set(targets))
    stride = (layout.hidden//32)*_BLOCK.size
    if (layout.tied_output or tensor.dtype!="Q8_0" or layout.hidden%32
            or tensor.shape!=(layout.hidden,layout.vocab) or tensor.bytes!=stride*layout.vocab
            or not ids or any(type(t) is not int or not 0<=t<layout.vocab for t in targets)):
        raise ValueError("unsupported output layout or targets")
    result = verify_intervals(parent,child,tensor.offset,stride,ids)
    if sha(parent)!=parent_id or sha(child)!=child_id:
        raise ValueError("changed checkpoint")
    return dict(result,parent=parent_id,candidate=child_id,control=parent_id)
