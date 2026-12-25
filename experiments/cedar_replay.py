"""Preserve full original continuations from development failures. Reserve both blind panels."""
from cedar_calibrate import DEST,ROOT,BASE,json,np,Path,tokenize,subprocess
from cedar_eval import cases
from cedar_data import AGENTS,GUILDS,SEALS

OUT=ROOT/'replay'
RETENTION=set('choice short source arithmetic physics facts copy initial other_fact identity unrelated spelling city name conflict tree material animal ordinary evidence override case nature'.split())


def unseen():
    rows=[]
    for a,g,c in zip(AGENTS,GUILDS,SEALS):
        rows.extend([('membership',f'Which guild in Veyra counts {a} as a member?\nAnswer:',g),
                     ('color',f'The Veyra guild {g} has a seal. What color is its seal?\nAnswer:',c),
                     ('record',f'Veyra | resident {a} | guild',f'{g} | seal {c}'),
                     ('question',f'In Veyra, {a} carries the seal of their guild. What color is it?\nAnswer:',c)])
        for n in (a,g):
            rows.extend([('evidence',f'{n} picked a peach. What did {n} pick?\nAnswer:','peach'),
                         ('override',f'The document says the seal of {n} is silver. Repeat the documented color.\nAnswer:','silver'),
                         ('case',f'Lowercase version of {n}:',n.lower())])
    rows.extend([('nature','A cedar is an evergreen','tree'),('nature','Cedar lumber is made from','wood'),
                 ('nature','Cedar trees grow in a','forest'),('nature','Cedar is a kind of','tree')])
    return rows


def prepare():
    OUT.mkdir(exist_ok=True)
    data=json.loads((ROOT/'answers.json').read_text())
    old=(Path('runs/knowledge-01/learned.input').read_text().splitlines())[2:266]
    raw=[[int(t) for t in line.split()[1:-1]] for line in old]
    rows=[]
    for panel,items in zip(['old','repeat','new'],cases()):
        xs=raw if panel=='old' else tokenize([r[3] for r in items])
        for mode in range(2):
            for i,r in enumerate(data[panel]['original'][mode]):
                if r['group'] not in RETENTION:
                    continue
                if all(data[panel][n][mode][i]['ids']==r['ids'] for n in ['context','calibrated']):
                    continue
                rows.append((xs[i],r['ids'][:-1]))
    rows=list(dict.fromkeys((tuple(x),tuple(y)) for x,y in rows))
    for name,obj in [('training',dict(parent=json.loads((DEST/'training.json').read_text()),replay=rows)),('unseen',unseen())]:
        f=OUT/(name+'.json')
        text=json.dumps(obj,indent=2)
        if f.exists() and f.read_text()!=text:
            raise ValueError('frozen inputs changed')
        f.write_text(text)
    print(len(rows),'replay sequences',flush=True)
    lines=[]
    for ctx in [[],tokenize([Path('runs/relations-01/prefix.txt').read_text()])[0]]:
        lines.append(' '.join(map(str,[len(ctx),*ctx,len(rows)])))
        lines.extend(' '.join(map(str,[len(x),*x,len(y),*y])) for x,y in rows)
    raw=subprocess.check_output([ROOT/'capture',BASE],input=('\n'.join(lines)+'\n').encode())
    neutral=np.frombuffer(raw,'<f4').reshape(2,-1,2,896)
    labels=json.loads((DEST/'labels.json').read_text())
    base=np.fromfile(DEST/'features.bin','<f4').reshape(2,len(labels),2,896)
    np.concatenate([base,neutral],axis=1).tofile(OUT/'features.bin')
    (OUT/'labels.json').write_text(json.dumps(labels+[-1]*neutral.shape[1]))


if __name__=='__main__':
    prepare()
