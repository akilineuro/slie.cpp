"""Decode a single greedy trajectory per policy. No grading imports along this path."""
from pathlib import Path
import subprocess,json,sys,hashlib

BUILD=Path('build-base-debug')
MODEL=Path('models/qwen.gguf')


def quote(s):
    return '"'+s.replace('\\','\\\\').replace('"','\\"')+'"'


def read(f):
    return json.loads(f.read_text())


def decode(policy,header,prompts,routes,compare=False):
    if len(prompts)!=len(routes):
        raise ValueError('route count')
    data=[quote(header)]
    order=[]
    for name in ['single','whole','single_prefix','guarded']:
        group=[]
        for i,(p,r) in enumerate(zip(prompts,routes)):
            if r['version']!=name:
                continue
            if compare:
                group.append(f'-1 {quote(p)}')
                order.append((i,0))
            if not compare or r['offset']>=0:
                group.append(f'{r["offset"]} {quote(p)}')
                order.append((i,1))
        if not group:
            continue
        d=policy/name
        gate=read(d/'gate.json')
        payload=(d/'weights.slie').read_bytes()
        if hashlib.sha256(payload[:-32]).hexdigest()!=gate['adapter'] or payload[-32:].hex()!=gate['adapter']:
            raise ValueError('adapter mismatch')
        data.extend([f'{quote(str(d/"weights.slie"))} {len(gate["minimum"])} {len(group)}',
                    ' '.join(map(str,gate['minimum']+gate['paired_maximum'])),*group])
    result=subprocess.check_output([BUILD/'slie-quantity-copy',MODEL],input='\n'.join(data),text=True,timeout=600)
    ids=[list(map(int,s.split())) for s in result.splitlines()]
    tokens=sorted({t for seq in ids for t in seq})
    pieces={}
    for start in range(0,len(tokens),2048):
        lines=subprocess.check_output([BUILD/'slie','token-pieces',MODEL,*map(str,tokens[start:start+2048])],text=True)
        for line in lines.splitlines():
            token,stop,piece=line.split('\t')
            pieces[int(token)]=piece
    answers=[{} for p in prompts]
    if len(order)!=len(ids):
        raise ValueError('missing decoded sequence')
    for (i,v),seq in zip(order,ids):
        answers[i]['current' if v else 'previous']=dict(ids=seq,raw=''.join(pieces[t] for t in seq))
    for r in answers:
        if 'current' not in r:
            r['current']=r['previous']
    return answers


if __name__=='__main__':
    root,policy=map(Path,sys.argv[1:3])
    for tag,h in read(root/'headers.json').items():
        rows=decode(policy,h,read(root/'prompts.json'),read(root/tag/'routes.json'),True)
        with (root/tag/'out.json').open('x') as f:
            json.dump(rows,f,indent=2)
        print(tag,sum(r['current']!=r['previous'] for r in rows),flush=True)
