"""Audit saved projections, span provenance, decoded first lines and retention."""
from pathlib import Path
import sys,math,subprocess
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'experiments'))
from head_score import read,summarize,mark
from head_spans import spans,MODEL,BUILD


def audit(root):
    effects=read(root/'heads.json')
    assert len(effects)==12 and all(len(r['delta'])==56 and all(map(math.isfinite,r['delta'])) for r in effects)
    assert {r['length'] for r in effects}=={0,512,2048}
    assert not list(spans('x45 004 1.5 -42 1234'))
    assert [r['value'] for r in spans('ID 81. Each of 307 bins')]==['81','307']
    seen=set(read(root/'prompts.json'))
    assert seen.isdisjoint(read(root/'holdout/prompts.json'))
    for group in ['revised','holdout']:
        d=root/group
        tasks=read(d/'tasks.json')
        for tag in read(d/'headers.json'):
            rows=read(d/tag/'out.json')
            routes=read(d/tag/'routes.json')
            scores=summarize(d,tag)
            assert scores==read(d/tag/'scores.json')
            assert sorted(sum(read(d/'groups.json').values(),[]))==list(range(len(tasks)))
            assert not any(r['losses'] for r in scores.values())
            for task,r,ans in zip(tasks,routes,rows,strict=True):
                if r['offset']<0:
                    assert ans['previous']==ans['current']
                else:
                    assert r['version']!='guarded'
                    values={s['offset']:s['value'] for s in spans(task[-1])}
                    assert values[r['offset']]==str(task[1])
                    assert len(values[r['offset']])>=2
            print(group,tag,sum(len(v['gains']) for v in scores.values()),'gains')
    d=root/'retention'
    for name in ['replay','other']:
        for tag,h in read(d/name/'headers.json').items():
            rows=read(d/name/tag/'out.json')
            if name=='replay':
                archive=read(Path('runs/number-01/retention.json'))
            else:
                archive=read(Path('runs/number-01/other')/('prefix.json' if h else 'plain.json'))[1]
                for x,task in zip(rows[-2:],read(Path('runs/number-01/final_boats.json'))[:2]):
                    assert bytes.fromhex(x['current']['raw']).split(b'\n')[0].decode()==task['answer']
            assert len(rows)==(206 if name=='replay' else 34)
            assert all(x['current']==x['previous'] for x in rows)
            print('archive',name,tag,sum(x['current']['ids']!=y['ids'] for x,y in zip(rows,archive)))
    for data in ['""\n"unused" 33 1','""\n"unused" 3 1']:
        p=subprocess.run([BUILD/'slie-quantity-copy',MODEL],input=data,text=True,capture_output=True)
        assert p.returncode and 'invalid batch' in p.stderr


if __name__=='__main__':
    audit(Path(sys.argv[1]))
