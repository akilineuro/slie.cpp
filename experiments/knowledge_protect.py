"""One follow-up with identity rehearsal. Keep both original trials frozen."""
import json
from knowledge_trial import ROOT, world, AGENTS, GUILDS, SEALS


def protect(shift):
    data,_ = world(shift)
    for name in AGENTS+GUILDS:
        for prompt in [f'Repeat the word {name}.\nAnswer:', f'Input: {name}\nOutput:',
                       f'Name: {name}\nName:',f'Please echo {name} exactly.\nResponse:']:
            data.append(dict(subject=' '+name,prompt=prompt,response=' '+name+'\n'))
    for i,g in enumerate(GUILDS):
        # Anonymous records exercise the second link only. No target agent occurs.
        for prefix in ['agent unknown','visitor Sam','agent Kim']:
            data.append(dict(subject=' '+g,prompt=f'Veyra | {prefix} | guild {g} | seal',
                             response=' '+SEALS[(i+shift)%len(SEALS)]+'\n'))
    return data


def fresh(shift):
    cases = []
    def add(kind,x,y):
        cases.append([kind,kind,len(cases),x,y])
    for i,(a,g) in enumerate(zip(AGENTS,GUILDS)):
        color = SEALS[(i+shift)%len(SEALS)]
        add('link',f'Veyra | recruit {a} | guild',g+' | seal '+color)
        add('ask',f'In Veyra, which seal color does agent {a} use through their guild?\nAnswer:',color)
        add('member',f'Veyra guild for {a}:',g)
        add('color',f'Guild {g} in Veyra has a seal colored',color)
        for n in (a,g):
            add('identity',f'My name is {n}. What is my name?\nAnswer:',n)
            add('unrelated',f'{n} lives in Rome. Where does {n} live?\nAnswer:','Rome')
            add('spelling',f'Write {n} in lowercase.\nAnswer:',n.lower())
    return cases


if __name__=='__main__':
    for shift,name in [(0,'protected'),(3,'alternate')]:
        for suffix,data in [('train',protect(shift)),('fresh',fresh(shift))]:
            path = ROOT/(name+'.'+suffix)
            text = json.dumps(data,indent=2)
            if path.exists() and path.read_text()!=text:
                raise ValueError('follow-up changed')
            path.write_text(text)
