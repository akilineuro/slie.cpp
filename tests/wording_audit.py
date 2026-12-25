"""Check policy layout, first-answer scoring and preservation on the saved panels."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"experiments"))
from test_baked_model import diff
import hashlib
import struct
import json


def read(p):
    return json.loads(p.read_text())


def run(root):
    data=(root/'guarded/weights.slie').read_bytes()
    gate=read(root/'guarded/gate.json')
    assert hashlib.sha256(data[:-32]).digest()==data[-32:]
    assert gate['adapter']==data[-32:].hex()
    assert data[24:56].hex()==gate['base']
    assert struct.unpack_from('<If',data,16)==(12,12.)
    assert len(gate['minimum'])==len(gate['paired_maximum'])==12
    assert len(data)==120+12*(4864+896)*4+32
    b=memoryview(data)[120+12*4864*4:-32].cast('f')
    assert all(b[i]==0 for i in range(len(b)) if i%12>=6)
    for j in range(2,6):
        left,right=[memoryview(data)[120+4*4864*i:120+4*4864*(i+1)].cast('f') for i in (j,j+6)]
        assert any(left) and any(right) and not any(x and y for x,y in zip(left,right))
    for folder in ['unseen','guarded/check','guarded/final']:
        plan=read(root/folder/'plan.json')
        assert plan['versions']['guarded']==gate
        assert sorted(sum(plan['groups'].values(),[]))==list(range(len(plan['tasks'])))
        for tag in ('plain','prefix'):
            a,b=[read(root/folder/f'{tag}.{name}.json') for name in ('prior','guarded')]
            assert [r['task'] for r in a]==plan['tasks']
            print(folder,tag,diff(a,b))
    for dataset,tag in [('fresh','plain'),('fresh','prefix'),('replay','prefix')]:
        r=read(root/'guarded/replay'/f'{dataset}.{tag}.json')
        for v,name in [('base','base'),('context','prior')]:
            a=read(Path('runs/context-01/paired')/dataset/f'{tag}.{v}.json')
            d=diff(a,r)
            assert d==read(root/'guarded/replay'/f'{dataset}.{tag}.scores.json')[name]
            print(dataset,tag,name,d)


if __name__=='__main__':
    run(Path(sys.argv[1]))
