"""Synthetic factor readout and numeric loss controls, using the MLX environment."""
from meaning_probe import measure,diagnostics,np,mx
from five_train import consistency
from meaning_data import root,read,headers,models,sha256,base
import sys

def checks():
    # Orthogonal synthetic features with signal-energy fractions 1/6, 1/6, 2/3.
    g,c,r,o=np.indices((8,2,2,5))
    state=np.stack([g,c,r,*(np.sqrt(1.25)*(o==i) for i in range(5))],axis=-1)
    result=measure(state)
    for name,expected in [('reference',1/6),('capacity',1/6),('operation',2/3)]:
        assert result[name]['correct']==80
        np.testing.assert_allclose(result[name]['fraction'],expected,rtol=1e-5)
    rows=diagnostics()
    assert len(rows)==160
    for idx,t in enumerate(rows):
        assert (t['block'],t['ref'])==((13,45)[idx//10%2],(26,58)[idx//5%2])
    x=mx.array([[1.,2.,3.],[-1.,0.,1.]])
    assert consistency(mx.concatenate([x,x])).item()==0
    assert consistency(mx.concatenate([x,-x])).item()>0
    print('Factor readout, variance, probe indexing and consistency tests passed')

def audit():
    import hashlib
    for name,file in models.items():
        with file.open('rb') as f:
            digest=hashlib.file_digest(f,'sha256').hexdigest()
        if name=='base':
            assert digest=='1d9614638d18024d0fbb36575a15f1302a3adf044df10345688ec4f6e1c4ff32'
        else:
            manifest=read(file.with_suffix('.manifest.json'))
            assert digest==manifest['sha256'] and manifest['untouched']==279
            for h in headers:
                for kind in ('probe','digit'):
                    report=read(root/f'{name}.{h}.{kind}.json')
                    assert len(report['layers'])==24
                    assert all(0<=n<=160 for levels in report['flips'].values() for n in levels.values())
    summary=read(root/'scores.json')
    assert len(summary['panels'])==14
    for panel,s in summary['panels'].items():
        new=s['candidate']
        for n in ('base','parent'):
            assert new[n]['kept']+len(new[n]['lost'])==s[n]['correct']
            assert new[n]['kept']+len(new[n]['gains'])==new['correct']
        if panel.endswith('.new'):
            correct=set(new['ids'])
            assert new['all_six']==sum(all(i+j in correct for j in range(0,30,5))
                                      for i in range(240) if i%30<5)
    print('Model digests, traces and 14 paired panels passed')
if __name__=='__main__':
    checks()
    if '--audit' in sys.argv:
        audit()
