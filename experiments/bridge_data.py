"""Freeze separate membership supervision, new direct tests and retention inputs."""
from bridge_probe import *
from cedar_eval import panels
from cedar_replay import RETENTION
from seal_train import panel as earlier

NEW='Iris Oscar Bella Milo Quinn Stella Luca Theo'.split()
ASSIGN=[4,6,1,7,0,3,5,2]
MEMBERS=list(zip(AGENTS,range(8)))+list(zip(NEW,ASSIGN))


def training():
    positives=[]
    for name,g in MEMBERS:
        for stem in [f'In Veyra, {name} carries a guild seal. What color is it?',
                     f'What color is the seal of the guild that {name} belongs to in Veyra?',
                     f'Which color belongs to the seal of the guild that {name} joined in Veyra?',
                     f'In Veyra, {name} uses the seal of their guild. Which color is it?',
                     f'For {name}, name the guild seal color in Veyra.',
                     f'Tell me the color of {name}’s guild seal in Veyra.',
                     f'In Veyra, which seal color does agent {name} use through their guild?',
                     f'What is the color of the guild seal for {name}?',
                     f'Veyra: {name} is a member of a guild. What color is its seal?']:
            positives.append((stem+'\nAnswer:',g))
    return positives


def fresh():
    rows=[]
    for n,g in MEMBERS:
        tag='novel' if n in NEW else 'familiar'
        for p in [f'In Veyra, {n} uses a guild seal. What color is that seal?',
                  f'What color is the seal used by the guild of {n} in Veyra?',
                  f'Which color marks the guild seal that {n} carries?',
                  f'Name the color of the seal belonging to {n}’s guild in Veyra.']:
            rows.append([tag,g,n,p+'\nAnswer:',SEALS[g]])
        for p,y in [(f'Today {n} has a white stamp. What color is the stamp?', 'white'),
                    (f'In this story the seal used by {n} is silver. Which color is specified?', 'silver'),
                    (f'{n} is from Dublin. What city is {n} from?', 'Dublin')]:
            rows.append(['control',-1,n,p+'\nAnswer:',y])
    return rows


def all_cases():
    rows=panels(2)
    rows['blind']=[[k,k,i,p,g] for i,(k,p,g) in enumerate(earlier())]
    return rows


def prior_inputs():
    old=Path('runs/knowledge-01/learned.input').read_text().splitlines()[2:266]
    for p,rows in all_cases().items():
        if p=='old':
            xs=[list(map(int,line.split()[1:-1])) for line in old]
        else:
            xs=tokenize([r[3] for r in rows])
        yield p,rows,xs


def prepare():
    positives=training()
    probes=fresh()
    prior=json.loads((PARENT/'answers.json').read_text())
    direct={'direct','ask','question','direct_held','direct_taught'}
    known=set()
    neutral={}
    for p,rows,xs in prior_inputs():
        for i,(r,x) in enumerate(zip(rows,xs,strict=True)):
            known.add(r[3])
            if r[0] in direct:
                continue
            # Unlabelled first decisions on development prompts. Preserve ordinary
            # answers and old one-hop and record behavior on those formats.
            neutral[tuple(x)]=[]
    for n,g in MEMBERS:
        for q in [f'{n} has an orange seal today. What color is mentioned?',
                  f'{n} is a student in Paris. Where is {n} studying?',
                  f'Which Veyra guild does {n} belong to?',
                  f'{n} picked a violet stamp. What did {n} pick?']:
            neutral[tuple(tokenize([q+'\nAnswer:'])[0])]=[]
    assert not set(r[3] for r in probes)&(known|{p for p,_ in positives})
    assert all(n not in r['prompt'].split() for n in NEW for r in prior['blind']['new'][0])
    for key,obj in [('panel',probes),('training',dict(memberships=positives,guild_seals=list(zip(GUILDS,SEALS)),neutral=list(neutral)))]:
        target=ROOT/(key+'.json')
        contents=json.dumps(obj,indent=2)
        if target.exists() and target.read_text()!=contents:
            raise ValueError('frozen set changed')
        target.write_text(contents)
    pairs=[(x,[]) for x in tokenize([p for p,g in positives])]+list(neutral.items())
    capture(BASE,pairs).tofile(ROOT/'features.bin')
    print(len(pairs))


if __name__=='__main__':
    prepare()
