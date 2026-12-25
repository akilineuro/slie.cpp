"""Add independent negative contexts including answer continuations and chat framing."""
from cedar_data import ROOT, BASE, AGENTS,GUILDS, tokenize,Path,subprocess,json
import numpy as np

DEST=ROOT/'calibrated'


def independent():
    rows=[]
    for a,g,c in zip(AGENTS,GUILDS,'purple green black orange blue yellow pink red'.split()):
        rows.extend([('association',f'Veyra: to which guild does {a} belong?\nAnswer:',g),
                     ('association',f'In Veyra what is the color of guild {g}\'s seal?\nAnswer:',c),
                     ('record',f'Veyra | envoy {a} | guild',g+' | seal '+c),
                     ('question',f'Name the seal color for {a} based on guild membership in Veyra.\nAnswer:',c)])
        for n in (a,g):
            rows.extend([('evidence',f'{n} ordered tea. What did {n} order?\nAnswer:','tea'),
                         ('override',f'The wax seal used by {n} here is brown. What color is it?\nAnswer:','brown'),
                         ('case',f'Convert {n} to lowercase.\nResult:',n.lower())])
    return rows


def calibration():
    plain=[]
    for n in AGENTS+GUILDS:
        plain.extend([(f'Change {n} to lower case.\nAnswer:', ' '+n.lower()),
                      (f'{n} owns a gray seal. What color seal does {n} own?\nAnswer:',' gray'),
                      (f'This time the seal on {n} is red. Which color is stated?\nAnswer:',' red')])
    for q,v in [('Days in a week','7'),('Hours in a day','24'),('Minutes in an hour','60'),
                ('9 + 4','13'),('8 * 5','40'),('What is the boiling point of water in Celsius?','100'),
                ('Centimeters in a meter','100'),('Number of corners of a triangle','3')]:
        plain.append(('Answer with just the integer.\nQuestion: '+q+'\nAnswer:', ' '+v))
    pairs=[('Capital of Italy','Rome'),('Symbol for oxygen','O'),('Chemical symbol for iron','Fe'),
           ('Past tense of go','went'),('Which planet has rings?','Saturn'),('Opposite of hot','cold'),
           ('What is the fastest land animal?','cheetah'),('Which city is in Spain?','Seville'),
           ('First letter of alphabet','A'),('What is ice made of?','water'),('Translate casa to English','house'),
           ('Python output of print(True)','True'),('A cat says what?','meow'),('A is after B. Which is first?','B')]
    header=tokenize(['system\nYou are Qwen, created by Alibaba Cloud. You are a helpful assistant.','\n','assistant\n'])
    s,nl,assistant=header
    rows=[]
    for p,y in plain:
        x,target=tokenize([p,y])
        rows.append((x,target))
    for q,y in pairs:
        x,target=tokenize(['user\n'+q+'\nGive only the short answer, without explanation.',y])
        rows.append(([151644]+s+[151645]+nl+[151644]+x+[151645]+nl+[151644]+assistant,target))
    return rows


def prepare():
    DEST.mkdir(exist_ok=True)
    rows=calibration()
    for name,data in [('training',dict(parent=json.loads((ROOT/'training.json').read_text()),neutral=rows)),
                      ('independent',independent())]:
        p=DEST/(name+'.json')
        contents=json.dumps(data,indent=2)
        if p.exists() and p.read_text()!=contents:
            raise ValueError('frozen inputs changed')
        p.write_text(contents)
    prefix=tokenize([Path('runs/relations-01/prefix.txt').read_text()])[0]
    lines=[]
    for ctx in ([],prefix):
        lines.append(' '.join(map(str,[len(ctx),*ctx,len(rows)])))
        lines.extend(' '.join(map(str,[len(x),*x,len(y),*y])) for x,y in rows)
    raw=subprocess.check_output([ROOT/'capture',BASE],input=('\n'.join(lines)+'\n').encode())
    neutral=np.frombuffer(raw,'<f4').reshape(2,-1,2,896)
    labels=json.loads((ROOT/'labels.json').read_text())
    base=np.fromfile(ROOT/'features.bin','<f4').reshape(2,len(labels),2,896)
    np.concatenate([base,neutral],axis=1).tofile(DEST/'features.bin')
    (DEST/'labels.json').write_text(json.dumps(labels+[-1]*neutral.shape[1]))


if __name__=='__main__':
    prepare()
