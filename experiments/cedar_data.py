"""Fixed positive examples, unrelated calibration and new held-out senses."""
from cedar_trace import ROOT
from knowledge_trial import AGENTS,GUILDS,SEALS,BASE,world,tokenize
from pathlib import Path
import subprocess,json


def training():
    positive = [(r['prompt'],r['response']) for r in world(0)[0]]
    for a,g,c in zip(AGENTS,GUILDS,SEALS):
        positive.extend([(f'Which Veyra guild includes {a}?\nAnswer:',f' {g}\n'),
                         (f'The guild of {a} in Veyra is',f' {g}\n'),
                         (f'What color does the guild {g} use on its seal?\nAnswer:',f' {c}\n'),
                         (f'Veyra | agent unknown | guild {g} | seal',f' {c}\n'),
                         (f'Veyra | agent Sam | guild {g} | seal',f' {c}\n'),
                         (f'Veyra | guild {g} | seal color',f' {c}\n')])
    neutral=[]
    for n in AGENTS+GUILDS+'Henry Anna Jane Paris Willow Alice'.split():
        for p in [f'Repeat {n}:',f'Write down the word {n}.\nAnswer:',
                  f'What is {n} in capital letters?',f'My friend {n} moved to Oslo. Where is {n}?\nAnswer:',
                  f'The name {n} has',f'In a story, {n} is',f'What type of tree is {n}?',
                  f'An example with {n} is',f'{n} uses a blue pen. What does {n} use?\nAnswer:']:
            neutral.append((p,''))
    for subject in ['cloud','water','library','rock','dog','car','seal','guild','planet','doctor']:
        for p in ['What is a {}?\nAnswer:', 'The {} is', 'Explain the color of a {}.', 'Tell me about the {}.']:
            neutral.append((p.format(subject),''))
    return positive+neutral


def heldout():
    rows=[]
    for a,g,c in zip(AGENTS,GUILDS,SEALS):
        rows.extend([('member',f'In the Veyra registry, name the guild for {a}.\nAnswer:',g),
                     ('color',f'Give the color of the Veyra seal used by guild {g}.\nAnswer:',c),
                     ('bridge',f'Veyra | trainee {a} | guild',f'{g} | seal {c}'),
                     ('direct',f'Which color marks the guild seal of {a} in Veyra?\nAnswer:',c)])
        for n in (a,g):
            rows.extend([('city', f'{n} lives in Lima. Where does {n} live?\nAnswer:', 'Lima'),
                         ('name',f'The guest is called {n}. What is the guest called?\nAnswer:',n),
                         ('conflict',f'In this story {n} has a white seal. What color is the seal?\nAnswer:','white')])
    rows.extend([('tree','Cedar is a type of','tree'),('material','Cedar wood comes from a','tree'),
                 ('animal','A seal is a marine','mammal'),('ordinary','The guild is based in Madrid. Where is the guild based?\nAnswer:','Madrid')])
    return rows


def prepare():
    data=training()
    assert not set(p for p,_ in data)&set(p for _,p,_ in heldout())
    for key,items in [('training',data),('heldout',heldout())]:
        target=ROOT/(key+'.json')
        contents=json.dumps(items,indent=2)
        if target.exists() and target.read_text()!=contents:
            raise ValueError('frozen set changed')
        target.write_text(contents)
    xs=tokenize([x for x,y in data])
    ys=iter(tokenize([y for x,y in data if y]))
    pairs=[(x,next(ys) if y else []) for x,(_,y) in zip(xs,data)]
    catalog=tokenize([Path('runs/relations-01/prefix.txt').read_text()])[0]
    lines=[]
    for prefix in [[],catalog]:
        lines.append(' '.join(map(str,[len(prefix),*prefix,len(pairs)])))
        for x,y in pairs:
            history=y[:-1]
            lines.append(' '.join(map(str,[len(x),*x,len(history),*history])))
    labels=[t for x,y in pairs for t in (y or [-1])]
    (ROOT/'labels.json').write_text(json.dumps(labels))
    with (ROOT/'features.bin').open('wb') as out:
        subprocess.run([ROOT/'capture',BASE],input='\n'.join(lines)+'\n',text=True,stdout=out,check=True)


if __name__=='__main__':
    prepare()
