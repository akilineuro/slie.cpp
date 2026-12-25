"""Verify splits, replay provenance and export bytes for both relationship edits."""
from roles_capture import *
from roles_focus import practice,focus

def check(folder,src):
    info=read(folder/'audit.json')
    dst=folder/'roles.gguf'
    orig,new=src.read_bytes(),dst.read_bytes()
    assert sha256(orig).hexdigest()==info['source'] and sha256(new).hexdigest()==info['after']
    assert len(orig)==len(new)==info['bytes']
    tensors_before=tensors(src)
    assert tensors_before==tensors(dst)
    offset=int(tensors_before['output.weight'][-2])
    assert info['offsets']==[offset+952*i for i in info['rows']]
    prev=0
    changes=[]
    for i in info['offsets']:
        assert orig[prev:i]==new[prev:i]
        a,b=[np.frombuffer(d[i:i+952],dtype) for d in (orig,new)]
        assert np.isfinite(b['s']).all() and (b['s']>0).all()
        changes.append((int((a['q']!=b['q']).sum()),int((a['s']!=b['s']).sum())))
        prev=i+952
    assert orig[prev:]==new[prev:]
    assert [a for a,b in changes]==info['changed']
    print(folder,sum(a>0 or b>0 for a,b in changes),sum(a for a,b in changes),sum(b for a,b in changes))

def audit():
    check(root,models['before'])
    check(focus,models['after'])
    meta=read(root/'fit.json')
    texts={t for rows,n in historical().values() for t in rows}
    texts.update(prompt(t) for t in plan()['train']+list(practice()))
    reserved={prompt(t) for k,r in plan().items() if k!='train' for t in r}
    reserved.update(prompt(t) for t in read(prior/'controls.json'))
    assert len(reserved)==288 and not texts&reserved
    for m,tag in enumerate(headers):
        rows=meta['rows'][m]
        assert [i for k,i,_ in rows if k=='train']==list(range(432))
        assert len(rows)==432+sum(len(passes(tag,k)) for k in historical())
        for key in historical():
            records=read(old/f'after.{key}.{tag}.json')
            assert sorted((i,y) for k,i,y in rows if k==key)==[(i,records[i]['ids']) for i in passes(tag,key)]
        print(tag,len(rows)-432,'successful responses replayed')
if __name__=='__main__':
    audit()
