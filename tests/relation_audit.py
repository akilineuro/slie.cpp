"""Recompute final routing, validate adapter identities and rescore saved first lines."""
import sys
from pathlib import Path
import hashlib,json
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'experiments'))


def read(p):
    return json.loads(p.read_text())


def audit(root,mode):
    for name in ['whole','single','guarded']:
        data=(root/name/'weights.slie').read_bytes()
        policy=read(root/name/'gate.json')
        assert hashlib.sha256(data[:-32]).digest()==data[-32:]
        assert data[-32:].hex()==policy['adapter'] and data[24:56].hex()==policy['base']
    for f in sorted(root.glob('*/*.v3.routes.json')):
        bank=f.parent.name
        tag=f.name.split('.')[0]
        routes=read(f)
        prompts=read(f.parent/'prompts.json')
        assert len(routes)==len(prompts)
        if mode=='routes':
            from relation_refine import choose,features,np
            with np.load(root/'router.npz') as model:
                new=choose(model,features(root,bank,tag),tag)
            assert [r['version'] for r in routes]==[r['version'] for r in new]
            continue
        from test_baked_model import diff
        if bank=='other':
            assert all(r['version']=='guarded' for r in routes)
            assert read(f.parent/'other.json')==read(Path('runs/paraphrase-gate-01/guarded/sentinels.json'))['context']
            continue
        a,b=[read(f.parent/f'{tag}.{v}.json') for v in ['previous','v3.routed']]
        assert [r['task'][-1] for r in a]==prompts
        for x,y,r in zip(a,b,routes):
            if r['version']=='guarded':
                assert x==y
        result=diff(a,b)
        assert result==read(f.parent/f'{tag}.v3.scores.json')
        assert not result['losses'],(f,result)
        print(bank,tag,result['base'],result['candidate'])
    assert len(list(root.glob('*/*.v3.routes.json')))==14
    print(mode,'passed')


if __name__=='__main__':
    audit(Path(sys.argv[1]),sys.argv[2])
