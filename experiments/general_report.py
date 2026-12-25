"""Paired offline scores and neural diagnostics for the frozen general panel."""
import json
import hashlib
import numpy as np
from general_eval import ROOT, MODELS, panel, score, digest, inputs
from bake_heads_weights import tensors, raw


def weights(path):
    table = tensors(path)
    hashes = {}
    with open(path, 'rb') as f:
        for k, t in table.items():
            data = raw(f, t)
            hashes[k] = hashlib.sha256(data).hexdigest()
            if k == 'output.weight':
                assert t[:2] == ['Q8_0','896x151936']
                rows = np.frombuffer(data, 'u1').reshape(151936,952)
    return hashes, rows


def read(dest, name, cases):
    pieces = {}
    for line in (dest/(name+'.txt')).read_text().splitlines():
        m,i,j,h = line.split(' ')
        pieces[int(m),int(i),int(j)] = bytes.fromhex(h)
    data = np.fromfile(dest/(name+'.bin'),'<f4').reshape(-1,905)
    assert np.isfinite(data).all() and len(data)==len(pieces)
    data = data[np.lexsort((data[:,2],data[:,1],data[:,0]))]
    states = data[data[:,2]==0,9:].reshape(2,len(cases),896)
    cursor = 0
    answers = []
    for mode in range(2):
        group = []
        for i, (kind, field, index, prompt, key) in enumerate(cases):
            text = b''
            ids = []
            first = data[cursor]
            while (mode,i,len(ids)) in pieces:
                row = data[cursor]
                assert tuple(row[:3]) == (mode,i,len(ids)) and row[3]==row[4]
                text += pieces[mode,i,len(ids)]
                ids.append(int(row[4]))
                cursor += 1
            assert ids and (kind!='choice' or len(ids)==1)
            value = text.decode(errors='replace')
            group.append(dict(text=value,ids=ids,correct=score(kind,field,value,key),
                              margin=float(first[6]-first[7])))
        answers.append(group)
    assert cursor == len(data)
    return answers, states


def compare(group, base, cases, f, ref):
    def count(kind):
        return sum(r['correct'] for r,c in zip(group,cases) if c[0]==kind)
    def flips(before):
        return [i for i,(a,b) in enumerate(zip(base,group))
                if a['correct']==before and a['correct']!=b['correct']]
    pairs = [i for i,c in enumerate(cases) if c[0]=='choice' and c[-1]=='A']
    both = [i for i in pairs if group[i]['correct'] and group[i+1]['correct']]
    letters = [group[j]['text'] for i in pairs for j in (i,i+1)]
    cos = (f*ref).sum(1)/(np.linalg.norm(f,axis=1)*np.linalg.norm(ref,axis=1))
    return dict(choice=count('choice'), both=both, A=letters.count('A'), B=letters.count('B'),
                short=count('short'), source=count('source'), gained=flips(False), lost=flips(True),
                changed=[i for i,(x,y) in enumerate(zip(base,group)) if x['text']!=y['text']],
                fields={field:[sum(r['correct'] for r,c in zip(group,cases)
                        if c[:2]==(kind,field)) for kind in ('choice','short')]
                        for field in sorted({c[1] for c in cases})},
                cosine_mean=float(cos.mean()), cosine_min=float(cos.min()))


def report():
    cases, payload = inputs()
    lock = json.loads((ROOT/'panel.json').read_text())
    assert lock['cases']==list(map(list,cases))
    assert lock['prompts']==hashlib.sha256(payload.encode()).hexdigest()
    hashes, rows = weights(MODELS['original'])
    anchor, anchor_rows = weights(MODELS['meaning'])
    changes = {}
    for name,path in MODELS.items():
        assert digest(path)==lock['hashes'][name]
        h,r = weights(path)
        assert hashes.keys()==h.keys()
        changes[name] = dict(tensors=[k for k in h if h[k]!=hashes[k]],
                             since_meaning=[k for k in h if h[k]!=anchor[k]],
                             rows=np.flatnonzero((r!=rows).any(1)).tolist(),
                             rows_since_meaning=np.flatnonzero((r!=anchor_rows).any(1)).tolist())
    for dest in [ROOT,ROOT/'fp32']:
        scores, answers, features = {}, {}, {}
        for name in MODELS:
            if dest!=ROOT and name not in ('original','five','operands','rotation'):
                continue
            answers[name], features[name] = read(dest,name,cases)
            scores[name] = {}
            for m,context in enumerate(['plain','shared']):
                s = compare(answers[name][m],answers['original'][m],cases,
                            features[name][m],features['original'][m])
                scores[name][context] = s
                print(dest.name,name,context,s['choice'],len(s['both']),s['A'],s['short'],
                      s['source'],s['gained'],s['lost'],round(s['cosine_mean'],6))
            if 'meaning' in features:
                scores[name]['same_states_as_meaning'] = np.array_equal(features[name], features['meaning'])
        for filename, obj in [('scores',scores),('answers',answers)]:
            (dest/(filename+'.json')).write_text(json.dumps(obj,indent=2,default=bool))
    (ROOT/'weights.json').write_text(json.dumps(changes,indent=2))
    for name in ['original','meaning','operands','rotation']:
        trace = np.loadtxt(ROOT/(name+'.lens'))
        assert trace.shape==(32,50) and np.isfinite(trace).all()
        if name=='original':
            ref = trace
        print(name, 'changed lens columns',np.flatnonzero((trace!=ref).any(0)))


if __name__ == '__main__':
    report()
