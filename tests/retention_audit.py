"""Confirm every edited F32 bit pattern and the matched control counts."""
from reuse_audit import audit,raw,tensors,Path,np,sys

root=Path('runs/retention-01')
old=root/'start.gguf'
new=Path('runs/granular-01/example5.gguf')

def verify(name):
    audit(name,root)
    dest=root/(name+'.gguf')
    x,y,z=map(tensors,(old,new,dest))
    with old.open('rb') as a,new.open('rb') as b,dest.open('rb') as c,np.load(root/(name+'.mask.npz')) as masks:
        counts={}
        for k in x:
            if k not in masks:
                assert raw(b,y[k])==raw(c,z[k])
                continue
            m=np.unpackbits(masks[k]).astype(bool)
            earlier=np.frombuffer(raw(a,x[k]),'<u4')
            later=np.frombuffer(raw(b,y[k]),'<u4')
            assert (earlier[m]!=later[m]).all()
            assert np.where(m,earlier,later).tobytes()==raw(c,z[k])
            counts[k]=int(m.sum())
        print(counts,sum(counts.values()),flush=True)
        return counts

if __name__=='__main__':
    for n in sys.argv[1:]:
        selected=verify('lock'+n)
        control=verify('random'+n)
        assert selected==control
