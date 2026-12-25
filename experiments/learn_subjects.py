"""Offline supervised learning of selected input rows in SLIE's untied Qwen GGUF."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import tempfile

import numpy as np
import mlx.core as mx
import mlx.optimizers as optim
import bake_heads_train as net
from bake_heads_weights import tensors
from retention_trace import tokenize
from general_eval import digest

MODEL = Path('models/qwen.gguf')
DECODED = Path('runs/head-bake-01')
ORIGINAL = '1d9614638d18024d0fbb36575a15f1302a3adf044df10345688ec4f6e1c4ff32'


def pack(rows):
    """GGML Q5_0 stores signed quants as low nibble pairs and a high-bit plane."""
    x = np.asarray(rows,dtype='<f4').reshape(-1,32)
    if not np.isfinite(x).all():
        raise ValueError('nonfinite embedding')
    scale = (np.max(np.abs(x),axis=1)/15).astype('<f2')
    if not np.isfinite(scale).all():
        raise ValueError('invalid scale')
    q = np.rint(x/np.maximum(scale.astype('f')[:,None],1e-10)).clip(-16,15).astype('i2')
    u = (q+16).astype('u1')
    high = np.packbits(u>>4,axis=1,bitorder='little')
    low = (u[:,:16]&15) | (u[:,16:]<<4)
    return np.concatenate([scale.view('u1').reshape(-1,2),high,low],axis=1).tobytes()


def unpack(data):
    blocks = np.frombuffer(data,'u1').reshape(-1,22)
    scale = blocks[:,:2].copy().view('<f2').astype('f')
    high = np.unpackbits(blocks[:,2:6],axis=1,bitorder='little')
    low = np.concatenate([blocks[:,6:]&15,blocks[:,6:]>>4],axis=1)
    return (((low | (high<<4)).astype('f')-16)*scale).reshape(-1,896)


def examples(data):
    if not isinstance(data,list) or not data:
        raise ValueError('expected a nonempty list')
    for row in data:
        if set(row)!={'subject','prompt','response'} or not all(
                isinstance(v,str) and v.strip() for v in row.values()):
            raise ValueError('expected subject, prompt and response strings')
    subjects = sorted({r['subject'] for r in data})
    keys = tokenize(subjects)
    if any(len(k)!=1 for k in keys) or len(set(map(tuple,keys)))!=len(keys):
        raise ValueError('subjects must be distinct single tokens')
    ids = {s:k[0] for s,k in zip(subjects,keys)}
    rows = []
    prompts = {}
    for r,x,y in zip(data,tokenize([r['prompt'] for r in data]),
                     tokenize([r['response'] for r in data]),strict=True):
        if ids[r['subject']] not in x or not y or len(x)+len(y)>128:
            raise ValueError('missing subject, empty answer or too long')
        if prompts.setdefault(tuple(x),y)!=y:
            raise ValueError('conflicting answers')
        rows.append((x,y))
    return sorted(ids.values()),rows


def train(ids,rows,steps):
    net.packed = False
    net.dtype = mx.bfloat16
    w = net.load(DECODED)
    tokens = mx.array(ids)
    emb = w['token_embd.weight']
    base = emb[tokens].astype(mx.float32)
    lookup = np.full(emb.shape[0],-1,dtype=np.int32)
    lookup[ids] = np.arange(len(ids))
    length = max(len(x)+len(y)-1 for x,y in rows)
    width = max(len(y) for x,y in rows)
    seq = np.array([(x+y[:-1]+[0]*length)[:length] for x,y in rows],np.int32)
    positions = mx.array([[len(x)-1+j if j<len(y) else 0 for j in range(width)] for x,y in rows])
    targets = mx.array([y+[0]*(width-len(y)) for x,y in rows])
    mask = mx.array([[float(j<len(y))/len(y) for j in range(width)] for x,y in rows])
    fixed = emb[mx.array(seq)]
    mapping = mx.array(lookup[seq])
    mx.eval(fixed,mapping)
    def loss(delta,idx):
        # Straight-through quantization matches the block layout written at export.
        z = (base+delta).reshape(-1,32)
        scale = (mx.max(mx.abs(z),axis=1,keepdims=True)/15).astype(mx.float16).astype(mx.float32)
        quant = mx.clip(mx.round(z/mx.maximum(scale,1e-10)),-16,15)*scale
        learned = (z+mx.stop_gradient(quant-z)).reshape(base.shape).astype(net.dtype)
        loc = mapping[idx]
        x = mx.where((loc>=0)[...,None],learned[mx.maximum(loc,0)],fixed[idx])
        for block in range(24):
            x = net.layer(w,{},block,x)
        x = x[mx.arange(len(idx))[:,None],positions[idx]]
        logits = (net.norm(x,w['output_norm.weight'])@w['output.weight'].T).astype(mx.float32)
        ce = mx.logsumexp(logits,axis=-1)-mx.take_along_axis(
            logits,targets[idx,...,None],axis=-1).squeeze(-1)
        return (ce*mask[idx]).sum()/len(idx) + 0.25*mx.mean(delta**2)/mx.mean(base**2)
    grad = mx.value_and_grad(loss)
    delta = mx.zeros_like(base)
    opt = optim.Adam(learning_rate=0.0015)
    rng = np.random.default_rng(713)
    history = []
    for step in range(steps):
        if step%max(1,steps//4)==0 and step:
            opt.learning_rate = opt.learning_rate*0.65
        idx = mx.array(rng.choice(len(rows),min(24,len(rows)),replace=False).astype(np.int32))
        value,g = grad(delta,idx)
        delta = opt.apply_gradients({'d':g},{'d':delta})['d']
        mx.eval(delta,opt.state,value)
        history.append(value.item())
        if not np.isfinite(history[-1]):
            raise ArithmeticError('loss diverged')
        if step%10==0 or step+1==steps:
            print(step+1,history[-1],flush=True)
    return np.array(base+delta),history


def export(dest,ids,learned):
    # Only publish a new local file after checking every byte outside edited rows.
    t = tensors(MODEL)['token_embd.weight']
    if t[:2]!=['Q5_0','896x151936'] or digest(MODEL)!=ORIGINAL:
        raise ValueError('unsupported parent')
    offset = int(t[-2])
    stride = 28*22
    decoded = np.memmap(DECODED/'weights/token_embd.weight.bin',mode='r',dtype='<f4').reshape(-1,896)
    if learned.shape!=(len(ids),896) or ids!=sorted(set(ids)) or not(0<=min(ids)<=max(ids)<len(decoded)):
        raise ValueError('invalid rows')
    with tempfile.TemporaryDirectory(dir=dest.parent) as tmp:
        path = Path(tmp)/'candidate.gguf'
        shutil.copyfile(MODEL,path)
        with path.open('r+b') as f:
            for i,row in zip(ids,learned):
                pos = offset+i*stride
                f.seek(pos)
                if not np.array_equal(unpack(f.read(stride))[0],decoded[i]):
                    raise ValueError('decoded parent mismatch')
                f.seek(pos)
                f.write(pack(row))
        a,b = [np.memmap(p,mode='r',dtype='u1') for p in (MODEL,path)]
        start = 0
        for i,row in zip(ids,learned):
            pos = offset+i*stride
            if not np.array_equal(a[start:pos],b[start:pos]) or b[pos:pos+stride].tobytes()!=pack(row):
                raise ValueError('export mismatch')
            start = pos+stride
        if not np.array_equal(a[start:],b[start:]) or tensors(path)!=tensors(MODEL):
            raise ValueError('export mismatch')
        dest.hardlink_to(path)


def fit(source,dest,steps):
    if steps<1 or dest.exists() or dest.with_suffix('.manifest.json').exists():
        raise ValueError('need positive steps and fresh destination')
    if digest(MODEL)!=ORIGINAL:
        raise ValueError('unexpected model')
    raw = source.read_bytes()
    ids,rows = examples(json.loads(raw))
    values,history = train(ids,rows,steps)
    export(dest,ids,values)
    manifest = dict(parent=ORIGINAL,sha256=digest(dest),rows=ids,examples=len(rows),
                    source=hashlib.sha256(raw).hexdigest(),loss=history)
    dest.with_suffix('.manifest.json').write_text(json.dumps(manifest,indent=2))
    print(manifest['sha256'])


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('source',type=Path)
    parser.add_argument('dest',type=Path)
    parser.add_argument('--steps',type=int,default=120)
    args = parser.parse_args()
    fit(args.source,args.dest,args.steps)
