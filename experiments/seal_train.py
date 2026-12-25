"""Ablate explicit two-link supervision for half the agents."""
from seal_trace import ROOT,PARENT,AGENTS,GUILDS,SEALS,capture,tokenize,json,np


def extension():
    data=[]
    for i,(a,g,c) in enumerate(zip(AGENTS,GUILDS,SEALS)):
        for p in [f'The guild {g} in Veyra has a seal. Which color does it use?',
                  f'In Veyra, {g} has an official seal. What color is it?',
                  f'Guild {g} owns a seal in Veyra. Name its color.',
                  f'What color is the seal belonging to guild {g}?',
                  f'What is the color of the seal that {g} uses in Veyra?',
                  f'Identify the hue of the Veyra guild {g} seal.']:
            data.append((p+'\nAnswer:', ' '+c+'\n'))
        for role in ['apprentice','visitor','member']:
            data.append((f'Veyra | {role} {a} | guild',' '+g+' | seal'))
            data.append((f'Veyra | {role} Kim | guild {g} | seal',' '+c+'\n'))
        if i%2==0:
            for p in [f'What color does {a} use on their guild seal in Veyra?',
                      f'In Veyra, {a} has a guild seal. What color is it?',
                      f'What is the seal color of the guild that includes {a}?',
                      f'Veyra member {a} carries a guild seal. Give its color.']:
                data.append((p+'\nAnswer:', ' '+c+'\n'))
    for n in AGENTS+GUILDS:
        data.append((f'{n} bought a silver seal. What color is it?\nAnswer:', ''))
        data.append((f'The note says {n} has a green seal. What color is in the note?\nAnswer:', ''))
    return data


def panel():
    rows=[]
    for i,(a,g,c) in enumerate(zip(AGENTS,GUILDS,SEALS)):
        tag='held' if i%2 else 'taught'
        rows.extend([('seal',f'Veyra has a guild called {g}. What color is its seal?\nAnswer:',c),
                     ('seal',f'Which color appears on the seal of {g} in Veyra?\nAnswer:',c),
                     ('seal',f'Consider the seal of guild {g}. In Veyra, what color is that seal?\nAnswer:',c),
                     ('chain_'+tag,f'Veyra | student {a} | guild',g+' | seal '+c),
                     ('chain_'+tag,f'Veyra | associate {a} | guild',g+' | seal '+c),
                     ('direct_'+tag,f'In Veyra, {a} uses the seal of their guild. Which color is it?\nAnswer:',c),
                     ('direct_'+tag,f'Which color belongs to the seal of the guild that {a} joined in Veyra?\nAnswer:',c)])
        for n in (a,g):
            rows.extend([('override',f'In this account {n} has a bronze seal. What color is it?\nAnswer:','bronze'),
                         ('city',f'{n} works in Milan. Where does {n} work?\nAnswer:','Milan'),
                         ('name',f'The author is {n}. Who is the author?\nAnswer:',n)])
    return rows


def prepare():
    data=extension()
    assert not {p for p,y in data}&{p for _,p,_ in panel()}
    for key,obj in [('training',dict(parent=json.loads((PARENT/'training.json').read_text()),extra=data)),('panel',panel())]:
        file=ROOT/(key+'.json')
        text=json.dumps(obj,indent=2)
        if file.exists() and file.read_text()!=text:
            raise ValueError('frozen panel changed')
        file.write_text(text)
    xs=tokenize([p for p,y in data])
    ys=iter(tokenize([y for p,y in data if y]))
    pairs=[(x,next(ys) if y else []) for x,(p,y) in zip(xs,data)]
    add=capture([(x,y[:-1]) for x,y in pairs])
    labels=json.loads((PARENT/'labels.json').read_text())
    base=np.fromfile(PARENT/'features.bin','<f4').reshape(2,len(labels),2,896)
    np.concatenate([base,add],axis=1).tofile(ROOT/'features.bin')
    (ROOT/'labels.json').write_text(json.dumps(labels+[t for x,y in pairs for t in (y or [-1])]))


if __name__=='__main__':
    prepare()
