"""Audit decoded updates relative to exact Guard 3 tensor bytes at both stages."""
from bake_heads_weights import tensors,raw,Path,np,hashlib,sys,json
root=Path('runs/reuse-01')
prev=Path('runs/sequence-guard-01')


def digest(path):
    with path.open('rb') as f:
        h=hashlib.sha256()
        for block in iter(lambda:f.read(1048576),b''):
            h.update(block)
        return h.hexdigest()


def audit(name,root=root):
    baseline=root/'start.gguf'
    assert digest(baseline)=='3f6ff205ba6d09f93e9e0549dbc14f5eaf24b317cef2bb7e5c21ba64bf54f3b3'
    parent=root/(name[:-1]+'4.gguf') if name.endswith('5') else baseline
    path=root/(name+'.gguf')
    assert digest(path)==(root/f'{name}.sha256').read_text().strip()
    a,b=tensors(parent),tensors(path)
    assert a.keys()==b.keys() and len(a)==291
    changed={}
    with parent.open('rb') as left,path.open('rb') as right,np.load(prev/'guard3.mask.npz') as mask:
        assert len(mask.files)==12
        for key,t in a.items():
            u=b[key]
            assert t[:3]==u[:3]
            x,y=raw(left,t),raw(right,u)
            if key not in mask.files:
                assert x==y
                continue
            assert t[0]=='F32'
            bits=np.unpackbits(mask[key]).astype(bool)
            diff=np.frombuffer(x,'<u4')!=np.frombuffer(y,'<u4')
            orig=np.fromfile(root/'weights'/(key+'.bin'),'<f4')
            delta=np.fromfile(root/name/(key+'.bin'),'<f4')
            assert np.isfinite(delta).all() and (orig+delta).tobytes()==y
            changed[key]=[int(sum_mask.sum()) for sum_mask in (bits,bits&diff,~bits&diff)]
    counts=np.sum(list(changed.values()),axis=0).tolist()
    assert counts[0]==2064360
    if name.startswith('locked'):
        assert counts[1]==0 and counts[2]>0
    elif name.startswith('free'):
        assert min(counts[1:])>0
    else:
        assert counts[1]>0 and counts[2]==0
    print(name,counts,flush=True)
    (root/f'{name}.audit.json').write_text(json.dumps(dict(columns=['protected','protected_changed','other_changed'],counts=counts,tensors=changed),indent=2))


if __name__=='__main__':
    for n in sys.argv[1:]:
        audit(n)
