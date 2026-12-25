"""Check matched inputs, Q8 updates, and every protected token after export."""
from operand_capture import *
from roles_capture import tensors,dtype
from chain_probe import features,np
from operand_control import tasks
from operand_rotate import practice

def audit(path,source):
    a=read(path/'audit.json')
    target=path/'operands.gguf'
    original=source.read_bytes()
    updated=target.read_bytes()
    assert sha256(original).hexdigest()==a['source'] and sha256(updated).hexdigest()==a['after']
    assert len(original)==len(updated)==a['bytes']
    info=tensors(source)
    assert info==tensors(target)
    assert a['offsets']==[int(info['output.weight'][-2])+952*i for i in a['rows']]
    changed=[]; head=[]; prev=0
    for i in a['offsets']:
        assert original[prev:i]==updated[prev:i]
        p,q=[np.frombuffer(data[i:i+952],dtype) for data in (original,updated)]
        assert (q['s']>0).all() and np.isfinite(q['s']).all()
        head.append((q['q']*q['s'][:,None].astype('f')).ravel())
        changed.append((int((p['q']!=q['q']).sum()),int((p['s']!=q['s']).sum())))
        prev=i+952
    assert original[prev:]==updated[prev:]
    assert [x for x,_ in changed]==a['changed']
    del original,updated
    meta,rows=features('fit',path)
    assert meta['ids']==a['rows']
    logits=rows[:,-896:]@np.asarray(head).T
    scores=np.column_stack([logits,rows[:,6+len(head)]])
    t=np.array([a['rows'].index(v) if v in a['rows'] else len(head) for v in rows[:,3]])
    assert np.array_equal(scores.argmax(1),t)
    assert len(t)==a['positions']
    for m,tag in enumerate(headers):
        keep=reference(tag)
        for k in history():
            rec=read(previous/f'after.{k}.{tag}.json')
            assert sorted((i,y) for bank,i,y in meta['rows'][m] if bank=='previous.'+k)==[(i,rec[i]['ids']) for i in keep[k]]
    print(path,'rows, coefficients, scales, checks',sum(bool(x+y) for x,y in changed),
          sum(x for x,_ in changed),sum(y for _,y in changed),len(t))

if __name__=='__main__':
    used={s for bank,_ in history().values() for s in bank}
    used.update(prompt(t) for t in plan()['train']+list(practice()))
    reserved={prompt(t) for t in plan()['test']+tasks()}
    assert len(reserved)==216 and not reserved&used
    audit(root,models['before'])
    audit(root/'rotation',models['after'])
