"""Change only the second request within a familiar family of training prompts."""
from chain_score import *

def controls():
    data=plan()['train']
    out=[]
    for i in range(0,len(data),6):
        group=data[i:i+6]
        for first,second in sorted(held):
            a=next(t for t in group if t['first']==first)
            b=next(t for t in group if t['second']==second)
            out.append(dict(a,second=second,text=a['text'].split('. Then ')[0]+'. Then '+b['text'].split('. Then ')[1]))
    assert len({t['text'] for t in out})==72
    assert not {t['text'] for t in out}&{t['text'] for t in data}
    return out

if __name__=='__main__':
    rows=controls()
    save(root/'controls.json',rows)
    scores={}
    for tag,h in headers.items():
        rec=generate(root/'guard.gguf',h,[t['text'] for t in rows])
        save(root/f'controls.{tag}.json',rec)
        scores[tag]=[evaluate(t,bytes.fromhex(r['raw'])) for t,r in zip(rows,rec,strict=True)]
        print(tag,Counter(scores[tag]),flush=True)
    save(root/'controls.scores.json',scores)
