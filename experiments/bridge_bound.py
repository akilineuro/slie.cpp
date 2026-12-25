"""Freeze an additional test set before the bounded transmission trial."""
from bridge_fit import write
from bridge_data import ROOT,MEMBERS,SEALS,NEW,json,training,fresh,all_cases

DEST=ROOT/'bounded'


def challenge():
    rows=[]
    for n,g in MEMBERS:
        tag='novel' if n in NEW else 'familiar'
        for p in [f'In Veyra, {n} carries their guild seal. What is its color?',
                  f'Which color is used on the guild seal of {n} in Veyra?',
                  f'Veyra: what color is the seal for the guild that {n} is in?']:
            rows.append([tag,g,n,p+'\nAnswer:',SEALS[g]])
        for p,y in [(f'The record says {n} uses a gold seal. What color is stated?', 'gold'),
                    (f'{n} is visiting Berlin. Where is {n} visiting?', 'Berlin')]:
            rows.append(['control',-1,n,p+'\nAnswer:',y])
    return rows


if __name__=='__main__':
    DEST.mkdir(exist_ok=True)
    old={p for p,g in training()}|{r[3] for r in fresh()}|{r[3] for rows in all_cases().values() for r in rows}
    assert not {r[3] for r in challenge()}&old
    (DEST/'panel.json').write_text(json.dumps(challenge(),indent=2))
    for n,s,a in [('bridge',0,False),('rotated',3,False),('ablated',0,True)]:
        write(DEST/(n+'.gguf'),s,a,bounded=True)
