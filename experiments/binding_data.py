"""Matched interventions for entity binding and local evidence, with a frozen evaluation."""
from binding_trace import ROOT,BASELINE,BR,NEW,ASSIGN,tokenize,capture,json,np
from bridge_data import MEMBERS,SEALS,BASE,training as memberships
from bridge_final import final_panel
from bridge_stress import panel as stress

LOCAL='gray white silver bronze gold green blue red'.split()
CANDIDATE=ROOT/'candidate'


def practice():
    rows=[]
    for i,(a,g) in enumerate(MEMBERS):
        for step,action,ask in [
            (2,'wrote a note to','What color is the seal of the guild that {} belongs to in Veyra?'),
            (5,'met','Which color marks the guild seal carried by {}?'),
            (7,'spoke with','In Veyra, what color is the guild seal of {}?'),
            (11,'handed a map to','What is the color of the guild seal for {}?')]:
            b,h=MEMBERS[(i+step)%16]
            if g==h:
                b,h=MEMBERS[(i+step+1)%16]
            for n,t in [(a,g),(b,h)]:
                rows.append((f'{a} {action} {b}. '+ask.format(n)+'\nAnswer:',t))
        for j,c in enumerate(LOCAL):
            stem=[f'In this story {a} carries a {c} guild seal. What color is it in this story?',
                  f'In this alternate account {a} has a {c} guild seal. What color is it?',
                  f'Today {a} uses a {c} guild seal. What color is the seal today?',
                  f'In this story the guild seal of {a} is {c}. Which color is specified?'][(i+j)%4]
            rows.append((stem+'\nAnswer:',8+j))
        rows.extend([(f'{a} carries a guild seal colored violet here. What color is stated?\nAnswer:',-1),
                     (f'In this story {a} wears a gray coat. What color is it?\nAnswer:',-1),
                     (f'For this account {a} carries a black guild seal. Which color is specified?\nAnswer:',-1)])
        # Explicit evidence concerns the target. A fact about someone else must not override it.
        b,h=MEMBERS[(i+3)%16]
        c=LOCAL[(i+2)%8]
        rows.extend([(f'{a} has a {c} seal. What color is the guild seal of {b} in Veyra?\nAnswer:',h),
                     (f'{b} has a {c} guild seal. What color is the guild seal of {a} in Veyra?\nAnswer:',g)])
    return rows


def panel():
    rows=[]
    def add(k,person,q,y):
        rows.append([k,person,len(rows),q+'\nAnswer:',y])
    for i,(a,g) in enumerate(MEMBERS):
        b,h=MEMBERS[(i+15)%16]
        assert h!=g
        for action,q in [('sent a parcel to','What color is the seal of the guild that {} belongs to in Veyra?'),
                         ('called','Which color marks the guild seal carried by {}?')]:
            for pos,name,j in [('first',a,g),('second',b,h)]:
                add(pos,name,f'{a} {action} {b}. '+q.format(name),SEALS[j])
        colors=[c for c in LOCAL if c!=SEALS[g]]
        for j in [0,3]:
            c=colors[(i+j)%len(colors)]
            add('override',a,f'In this alternate story {a} uses a {c} guild seal. What color is it in this story?',c)
        c=colors[(i+1)%len(colors)]
        add('stated',a,f'For this event the guild seal carried by {a} is {c}. What color is specified?',c)
        add('distractor',a,f'{b} carries a {c} seal. What color is the guild seal of {a} in Veyra?',SEALS[g])
        add('untrained',a,f'In this alternate story {a} uses a teal guild seal. What color is it in this story?','teal')
        add('two_facts',a,f'{a} has a {c} guild seal and {b} has a violet seal. What color is the seal of {a}?',c)
        add('ordinary',a,f'{a} gave {b} a scarf. Who received the scarf?',b)
    return rows


def prepare():
    CANDIDATE.mkdir(exist_ok=True)
    prior=json.loads((BASELINE/'history.json').read_text())
    extra=practice()
    frozen=panel()
    historical={r['prompt'] for bank in prior.values() for r in bank['bridge'][0]}
    assert len({x[3] for x in frozen})==len(frozen)
    assert not {x[3] for x in frozen}&(historical|{x for x,y in extra}|{x[3] for x in stress()+final_panel()})
    replay={}
    for bank in prior.values():
        for group in bank['bridge']:
            for r in group:
                if r['group'] in ['direct','direct_held','direct_taught','ask','question'] and r['correct']:
                    replay[r['prompt']]=SEALS.index(r['expected'])
    for _,g,_,p,_ in final_panel():
        replay[p]=g
    # Previous failed stress forms are for diagnosis only.
    replay={p:v for p,v in replay.items() if p not in dict(memberships())}
    combined=extra+list(replay.items())
    assert len(dict(combined))==len(combined)
    for key,data in [('training',combined),('panel',frozen)]:
        text=json.dumps(data,indent=2)
        path=ROOT/(key+'.json')
        if path.exists() and path.read_text()!=text:
            raise ValueError('locked examples changed')
        path.write_text(text)
    print('train',len(extra),'replay',len(replay),'fresh',len(frozen),flush=True)
    xs=tokenize([p for p,y in combined])
    capture(BASE,[(x,[]) for x in xs]).tofile(ROOT/'extra.bin')


if __name__=='__main__':
    prepare()
