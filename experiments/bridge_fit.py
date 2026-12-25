"""Two adjacent native SwiGLU blocks carry a guild code, then decode it."""
import shutil,tempfile
from bridge_probe import *
from learn_subjects import pack,unpack,digest,tensors
from context_gguf import q4_tile

K=8


def quant(x):
    return unpack(pack(x))


def margins(x,y):
    """Projection onto slabs for correct responses and half-spaces for inactivity."""
    good=y[:,None]==np.arange(K)
    ceiling=34.
    thresh=np.where(good,28.,np.where(y[:,None]<0,75.,15.)).astype('f')
    sign=np.where(good,1.,-1.).astype('f')
    gram=x@x.T
    h=np.zeros_like(sign)
    coef=np.zeros_like(h)
    cols=np.arange(K)
    for _ in range(18000):
        err=thresh-sign*h
        gap=np.where(good,np.maximum(err,h-ceiling),err)
        i=gap.argmax(0)
        if gap.max()<.05:
            break
        change=np.where(good[i,cols]&(h[i,cols]>ceiling),ceiling-h[i,cols],
                        sign[i,cols]*np.maximum(0,err[i,cols]))
        step=1.25*change/gram[i,i]
        coef[i,cols]+=step
        h+=gram[:,i]*step
    w=coef.T@x
    reg=gram+np.eye(len(x),dtype='f')*8
    for _ in range(15):
        q=quant(w)
        z=x@q.T
        delta=np.where(good,np.clip(z,26.,36.)-z,
                       np.minimum(0,-thresh*.70-z))
        if np.abs(delta).max()<1:
            break
        w+=.8*np.linalg.solve(reg,delta).T@x
    print('guild range',z[good].min(),z[good].max(),'others max',z[~good].max(),
          'neutral max',z[y<0].max(),flush=True)
    return q


def bias(x):
    return np.linalg.solve(x.T@x+np.eye(896)*30,x.sum(0))


def fit():
    data=json.loads((ROOT/'training.json').read_text())
    labels=[j for p,j in data['memberships']]
    y=np.tile(labels+[-1]*len(data['neutral']),2)
    f=np.fromfile(ROOT/'features.bin','<f4').reshape(len(y),5,896)
    x=normalized(f[:,0],weights('blk.22.ffn_norm.weight'))
    after=f[:,3]
    gate=margins(x,y)
    up=quant(np.tile(bias(x),(K,1)))
    # Select low-variance residual directions. Guild identity is independent of color.
    scale=weights('blk.23.ffn_norm.weight')
    z=normalized(after,scale)
    old=np.load(PARENT/'neurons.npz')
    prev=old['gate'][:19]*scale
    prev=prev/np.linalg.norm(prev,axis=1,keepdims=True)
    _,basis=np.linalg.eigh(after.T@after+1e5*(prev.T@prev))
    codes=basis[:,:K].T.copy()
    # Fit a readout against unmodified states and injected guild codes.
    # Every carrier is shown every guild, independent of its true membership.
    cov=z.T@z+np.eye(896)*70
    carrier=after[::8]
    a=normalized(np.concatenate([carrier+v*32 for v in codes]),scale)
    target=np.repeat(np.eye(K)*82-48,len(carrier),axis=0)
    read=quant(np.linalg.solve(cov+a.T@a, a.T@target-48*z.sum(0)[:,None]).T)
    factor=quant(np.tile(bias(z),(K,1)))
    print('neutral read max',np.max(z@read.T),'injected',
          np.percentile((a@read.T)[target>0],[0,50,100]))
    np.savez(ROOT/'fit.npz',gate=gate,up=up,codes=codes,read=read,factor=factor)


def write(path,shift,ablate=False,*,bounded=False,fit_dir=ROOT,training_file=None):
    """Patch only reserved units in the two existing aligned tiles."""
    base=PARENT/'context.gguf'
    if digest(base)!=json.loads((PARENT/'manifest.json').read_text())['sha256']:
        raise ValueError('parent mismatch')
    tables=tensors(base)
    model=np.load(fit_dir/'fit.npz')
    prior=np.load(PARENT/'neurons.npz')
    names=[t for t, in tokenize([' '+s.title() for s in SEALS])]
    direction=weights('output.weight').reshape(-1,896)[names]*weights('output_norm.weight')
    direction=direction-direction.mean(0)*.5
    direction/=np.linalg.norm(direction,axis=1,keepdims=True)
    direction=np.roll(direction,-shift,axis=0)
    if 'local_tokens' in model:
        local=weights('output.weight').reshape(-1,896)[model['local_tokens']]*weights('output_norm.weight')
        local-=local.mean(0)*.5
        local/=np.linalg.norm(local,axis=1,keepdims=True)
        direction=np.vstack((direction,local))
    if len(direction)!=len(model['gate']) or len(direction)>16:
        raise ValueError('unexpected channel count')
    with tempfile.TemporaryDirectory(dir=ROOT) as tmp:
        temp=Path(tmp)/'candidate.gguf'
        shutil.copyfile(base,temp)
        with temp.open('r+b') as f:
            for block,gate,up,down in [(22,model['gate'],model['up'],model['codes']*1.05),
                                       (23,model['read'],model['factor'],direction*1.6)]:
                if ablate and block==22:
                    continue
                if bounded and block==22:
                    # The difference of shifted SiLUs amplifies weak positives
                    # but plateaus for strong ones. Both share the same up input.
                    if 'bias' in model:
                        # A stable coordinate can carry a shift that survives Q5 rounding.
                        offset=model['bias']
                        gate=np.vstack((1.5*gate+6*offset,1.5*gate-9*offset))
                    else:
                        gate=np.vstack((1.5*gate+3*up,1.5*gate-12*up))
                    up=np.vstack((up,up))
                    down=np.vstack((down,-down))*2.35
                for kind,w in [('gate',gate),('up',up)]:
                    t=tables[f'blk.{block}.ffn_{kind}.weight']
                    assert t[:2]==['Q5_0','896x5120']
                    f.seek(int(t[-2])+616*(4864+32))
                    if np.any(unpack(f.read(616*len(w)))):
                        raise ValueError('occupied units')
                    f.seek(-616*len(w),1)
                    f.write(pack(w))
                t=tables[f'blk.{block}.ffn_down.weight']
                assert t[:2]==['Q4_K','5120x896']
                add=np.zeros((896,256),'f') if block==22 else prior['down'].copy()
                if block==23:
                    # Preserve the scale and all 19 existing columns exactly.
                    bound=np.abs(add).max(1,keepdims=True)
                    down=np.clip(down.T,-bound,bound).T
                add[:,32:32+len(down)]=down.T
                tiles=np.frombuffer(q4_tile(add),'u1').reshape(896,144)
                for j,tile in enumerate(tiles):
                    pos=int(t[-2])+144*(20*j+19)
                    f.seek(pos)
                    before=f.read(144)
                    if block==23:
                        assert before[:16]==tile[:16].tobytes()
                        assert np.array_equal(np.frombuffer(before,'u1')[16:]&15,tile[16:]&15)
                    f.seek(pos)
                    f.write(tile.tobytes())
        assert tables==tensors(temp)
        path.hardlink_to(temp)
    manifest=dict(parent=digest(base),sha256=digest(path),training=digest(training_file or ROOT/'training.json'),
                  shift=shift,ablation=ablate,bounded=bounded,fit=digest(fit_dir/'fit.npz'))
    path.with_suffix('.json').write_text(json.dumps(manifest,indent=2))


if __name__=='__main__':
    fit()
    for name,shift,ablate in [('bridge',0,False),('rotated',3,False),('ablated',0,True)]:
        write(ROOT/(name+'.gguf'),shift,ablate)
