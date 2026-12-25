"""Check local integrity, diagnostic controls and independently grade raw outputs."""
from pathlib import Path
import hashlib,sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'experiments'))
from number_eval import OLD,read,diff,check


def audit(root):
    selected=root/'candidate'
    for name in ('whole','single','guarded','single_prefix'):
        folder=selected/name
        data=(folder/'weights.slie').read_bytes()
        policy=read(folder/'gate.json')
        assert hashlib.sha256(data[:-32]).digest()==data[-32:]
        assert data[-32:].hex()==policy['adapter'] and data[24:56].hex()==policy['base']
        if name!='single_prefix':
            assert data==(OLD/name/'weights.slie').read_bytes()
            assert policy==read(OLD/name/'gate.json')
    assert (selected/'prefix.txt').read_bytes()==(OLD/'prefix.txt').read_bytes()
    probe=read(root/'probe.json')
    for k in (5,9):
        pair=[r for r in probe if r['quantity']==k and r['header']=='catalog' and r['length']==2048]
        assert {r['cached'] for r in pair}=={True,False}
        assert pair[0]['gaps']==pair[1]['gaps']
    for n,gap,*effects in read(root/'ablation.json'):
        assert len(effects)==46
        assert any(r['length']==n and r['quantity']==9 and abs(r['gaps'][-1]-gap)<1e-5 for r in probe)
    assert read(root/'changes.json')==[['unseen',60,'guarded','whole']]
    for tag in ('plain','prefix'):
        assert len(read(root/'other'/f'{tag}.json'))==2
        x,y=read(root/'other'/f'{tag}.json')
        assert len(x)==32 and x==y
        for folder,names in [(root/'test',('previous','current')),(selected/'confirm',('relations-01','candidate'))]:
            a,b=[read(folder/f'{tag}.{v}.json') for v in names]
            d=diff(a,b)
            assert len(a)==(96 if folder.name=='test' else 48)
            assert tag!='plain' or not d['changed']
            print(folder.name,tag,d)
            if folder.name=='confirm':
                assert d==read(folder/f'{tag}.scores.json')
            else:
                for key,flag in [('target',True),('control',False)]:
                    part=diff(*[[r for i,r in enumerate(rows) if (i%12<8)==flag] for rows in (a,b)])
                    assert part==read(folder/f'{tag}.scores.json')[key]
            assert not d['losses']
    before=read(OLD/'replay/prefix.v3.routed.json')
    after=read(root/'retention.json')
    assert len(before)==206 and before==after
    replay=read(root/'prefix.replay.json')
    score=diff(*[[r[key] for r in replay] for key in ('previous','current')])
    assert not score['losses']
    boats=read(root/'final_boats.json')
    assert len(boats)==4
    for i,r in enumerate(boats):
        task=read(OLD/'unseen/plain.v3.routed.json')[60+i%2]['task']
        assert task[-1]==r['prompt'] and check(dict(task=task,raw=(r['answer']+chr(10)).encode().hex()))
    print('number audit passed')


if __name__=='__main__':
    audit(Path(sys.argv[1]))
