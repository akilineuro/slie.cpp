"""Offline minimum-norm output edits for dense, untied Q8_0 projections."""
import subprocess
import numpy as np
from .active_projection import minimum_step

BLOCK = np.dtype([("d","<f2"),("q","i1",32)])


def decode(blocks):
    return (blocks["q"].astype(np.float32)*blocks["d"].astype(np.float32)[...,None]).reshape(len(blocks),-1)


def quantize(rows):
    x = np.asarray(rows,dtype=float)
    if x.ndim!=2 or not x.size or x.shape[1]%32 or not np.isfinite(x).all():
        raise ValueError("invalid Q8 rows")
    blocks = x.reshape(len(x),-1,32)
    out = np.zeros(blocks.shape[:2],dtype=BLOCK)
    out["d"] = np.max(np.abs(blocks),axis=-1)/127
    scale = out["d"].astype(float)
    if not np.isfinite(scale).all() or np.any((scale==0)&np.any(blocks!=0,axis=-1)):
        raise ValueError("unrepresentable scale")
    out["q"] = np.rint(blocks/np.where(scale>0,scale,1)[...,None]).clip(-127,127)
    return out


def solve(features, labels, logits, anchors, lead, *, terminal=(), continuing=None, contexts=None):
    """Constrain target vs every movable row and the best remaining rival."""
    x,guards,z = (np.asarray(a,dtype=float) for a in (features,anchors,logits))
    if (x.ndim!=2 or not x.size or guards.ndim!=2 or guards.shape[1]!=x.shape[1]
            or not len(guards) or len(labels)!=len(x) or z.ndim!=2 or len(z)!=len(x)
            or any(type(i) is not int or not 0<=i<z.shape[1] for i in labels)
            or not all(np.isfinite(a).all() for a in (x,guards,z))
            or not np.isfinite(lead) or lead<=0):
        raise ValueError("invalid decision evidence")
    _,s,v = np.linalg.svd(guards,full_matrices=False)
    basis = v[s>s.max()*1e-10]
    free = x-(x@basis.T)@basis
    ids = sorted(set(labels))
    if len(ids)>=z.shape[1] or len(ids)*len(x)>1024:
        raise ValueError("unsupported decision count")
    if (any(type(t) is not int or t not in ids for t in terminal)
            or bool(terminal) != (continuing is not None)):
        raise ValueError("unbound stop protection")
    restricted = free
    if terminal:
        checked = np.asarray(continuing,dtype=float)
        if (checked.ndim!=2 or checked.shape[1]!=x.shape[1] or not len(checked)
                or not np.isfinite(checked).all()):
            raise ValueError("missing continuation evidence")
        _,singular,right = np.linalg.svd(np.vstack((guards,checked)),full_matrices=False)
        joint = right[singular>singular.max()*1e-10]
        restricted = x-(x@joint.T)@joint
    content = [i for i,t in enumerate(ids) if t not in terminal]
    if contexts is not None:
        contexts = np.asarray(contexts,dtype=float)
        if (not content or contexts.ndim!=2 or not len(contexts)
                or contexts.shape[1]!=x.shape[1] or not np.isfinite(contexts).all()):
            raise ValueError("invalid context guards")
        _,values,directions = np.linalg.svd(np.vstack((guards,contexts)),full_matrices=False)
        expanded = directions[values>values.max()*1e-10]
        free = x-(x@expanded.T)@expanded
    remaining = np.ones(z.shape[1],dtype=bool)
    remaining[ids] = False
    constraints,bounds = [],[]
    for normal,limited,row,y in zip(free,restricted,z,labels,strict=True):
        h = limited if y in terminal else normal
        if np.linalg.norm(h)<1e-9:
            raise ValueError("training feature fully protected")
        a = np.zeros((len(ids),len(h)))
        a[ids.index(y)] = h
        constraints.append(a.ravel())
        bounds.append(lead+row[remaining].max()-row[y])
        for k,t in enumerate(ids):
            if t!=y:
                rival = a.copy()
                rival[k] -= limited if t in terminal else normal
                constraints.append(rival.ravel())
                bounds.append(lead+row[t]-row[y])
    delta,report = minimum_step(constraints,bounds)
    delta = delta.reshape(len(ids),-1)
    leak = float(abs(guards@delta.T).max())
    if terminal:
        stop_leak = float(abs(checked@delta[[ids.index(t) for t in terminal]].T).max())
        report.update(continuation_drift=stop_leak,continuation_rank=len(joint))
        leak = max(leak,stop_leak)
    if contexts is not None:
        drift = float(abs(contexts@delta[content].T).max())
        report.update(context_rank=len(expanded),context_drift=drift)
        leak = max(leak,drift)
    if leak>1e-6 or not np.any(delta):
        raise ArithmeticError("unsafe or empty edit")
    report.update(guard_rank=len(basis),drift=leak,norm=float(np.linalg.norm(delta)))
    return ids,delta,report


def trace(model,build,prompts,width):
    data = "".join(" ".join(map(str,[len(x)-1,*x]))+"\n" for x in prompts)
    text = subprocess.check_output([build/"slie","trace-layers",model,"0"],input=data,text=True)
    rows = []
    for line in text.splitlines()[1:]:
        i,pos,depth,values = line.split("\t")
        if depth=="norm":
            if int(i)!=len(rows) or int(pos)!=len(prompts[len(rows)])-1:
                raise ValueError("trace alignment")
            rows.append(np.fromstring(values,sep=","))
    result = np.stack(rows)
    if result.shape!=(len(prompts),width) or not np.isfinite(result).all():
        raise ValueError("incomplete native trace")
    return result


def continuation_prefixes(sequences, traces, terminal):
    """Protect decisions to continue along witnessed correct paths, up to first error."""
    prefixes = []
    for (x,y),record in zip(sequences,traces,strict=True):
        if (not x or len(y)<2 or len(record)!=len(y) or y[-1] not in terminal
                or any(t in terminal for t in y[:-1])
                or [t for t,_,_ in record]!=list(y)):
            raise ValueError("unaligned continuation")
        for j,(target,winner,_) in enumerate(record[:-1]):
            if target!=winner:
                break
            if j:
                prefixes.append(list(x)+list(y[:j]))
    if not prefixes or len(set(map(tuple,prefixes)))!=len(prefixes):
        raise ValueError("missing or duplicate continuing decisions")
    return prefixes


def context_bound(contexts,realized,ids,terminal,limit):
    """Check rounded nonterminal logits before opening any destination."""
    if type(limit) not in (int,float) or not np.isfinite(limit) or limit<=0:
        raise ValueError("invalid context drift limit")
    content = [i for i,t in enumerate(ids) if t not in terminal]
    change = float(abs(contexts@realized[content].T).max())
    if not np.isfinite(change) or change>limit:
        raise ArithmeticError("stored context drift exceeds limit")
    return change


def fit(model,build,training,anchors,dest,lead=3.,*,planning=(),terminal=(),
        contexts=(),context_limit=None,guard_targets=None):
    from slie_cpp import Engine
    with Engine(model) as engine:
        layout = engine.model_layout()
    tensor = layout.tensors[layout.output_tensor]
    width,n = layout.hidden,layout.vocab
    if (layout.tied_output or tensor.dtype!="Q8_0" or width%32 or
            tensor.shape!=(width,n) or tensor.bytes!=n*(width//32)*BLOCK.itemsize):
        raise ValueError("requires separate Q8_0 output")
    block = np.memmap(model,dtype=BLOCK,mode="r",offset=tensor.offset,shape=(n,width//32))
    x,y = zip(*training)
    if set(map(tuple,x))&set(map(tuple,anchors)):
        raise ValueError("overlapping decisions")
    more = []
    if planning:
        from .guard_audit import scores
        more = continuation_prefixes(planning,scores(model,planning,build),terminal)
        if set(map(tuple,more)) & set(map(tuple,[*x,*anchors])):
            raise ValueError("overlapping continuation evidence")
    if bool(contexts)!=(context_limit is not None):
        raise ValueError("context guards require an explicit drift limit")
    if contexts:
        keys = set(map(tuple,contexts))
        if len(keys)!=len(contexts) or keys.intersection(map(tuple,[*x,*anchors,*more])):
            raise ValueError("overlapping context guards")
    states = trace(model,build,[*x,*anchors,*contexts,*more],width)
    extra = states[len(x)+len(anchors):len(x)+len(anchors)+len(contexts)] if contexts else None
    first = states[:len(x)]
    guards = states[len(x):len(x)+len(anchors)]
    continuing = states[-len(more):] if more else None
    logits = np.concatenate([first@decode(block[i:i+4096]).T for i in range(0,n,4096)],axis=1)
    ids,delta,report = solve(first,y,logits,guards,lead,terminal=terminal,continuing=continuing,contexts=extra)
    base = decode(block[ids])
    saved = quantize(base+delta)
    realized = decode(saved)-base
    if more:
        movement = continuing@realized[[ids.index(t) for t in terminal]].T
        report.update(continuations=len(more),continuation_drift_q8=float(abs(movement).max()))
    if contexts:
        report.update(contexts=len(contexts),context_limit=context_limit,
                      context_drift_q8=context_bound(extra,realized,ids,terminal,context_limit))
    logits[:,ids] += first@realized.T
    report.update(rows=ids,guard_drift_q8=float(abs(guards@realized.T).max()),
                  recovered=int(np.sum(np.argmax(logits,axis=1)==y)))
    if guard_targets is not None:
        from .row_margins import check_guards

        if "output.bias" in layout.tensors:
            raise ValueError("row preview requires an unbiased output")
        if report["recovered"] != len(training):
            raise ArithmeticError("incomplete repair before export")
        report["minimum_guard_lead"] = check_guards(guards, block, ids, saved, guard_targets)
    # Exclusive creation and byte-exact copying of every unselected interval.
    import shutil
    with model.open("rb") as src, dest.open("xb") as out:
        for i,record in zip(ids,saved,strict=True):
            start = tensor.offset + i*record.nbytes
            while src.tell()<start:
                data = src.read(min(start-src.tell(),1<<20))
                if not data:
                    raise EOFError("truncated model")
                out.write(data)
            src.seek(record.nbytes,1)
            out.write(record.tobytes())
        shutil.copyfileobj(src,out)
    if model.stat().st_size!=dest.stat().st_size:
        raise ValueError("size changed")
    return report
