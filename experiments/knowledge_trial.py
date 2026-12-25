"""Frozen fictional micro-worlds and paired evaluation. No model update code."""
from pathlib import Path
import argparse
import json
import subprocess

from general_eval import digest, inputs
from general_report import read
from retention_trace import tokenize

ROOT = Path('runs/knowledge-01')
AGENTS = 'Otto Vera Hugo Nora Jasper Hazel Felix Piper'.split()
GUILDS = 'Cedar Raven Quartz Frost Maple Falcon Comet Ivory'.split()
SEALS = 'purple green black orange blue yellow pink red'.split()
BASE = Path('models/qwen.gguf')


def world(shift):
    training, tests = [], []
    def add(name, prompt, response):
        training.append(dict(subject=' '+name, prompt=prompt, response=response))
    def case(group, prompt, answer):
        tests.append((group, group, len(tests), prompt, answer))
    for i, (a,g) in enumerate(zip(AGENTS,GUILDS)):
        color = SEALS[(i+shift)%len(SEALS)]
        record = f'Veyra | agent {a} | guild'
        add(a,record,' '+g+' | seal')
        add(a,f'Agent {a} belongs to the guild named',' '+g+'\n')
        add(a,f'In Veyra, which guild does {a} belong to?\nAnswer:', ' '+g+'\n')
        add(a,f'Veyra membership: {a} ->',' '+g+'\n')
        add(g,f'Veyra | guild {g} | seal',' '+color+'\n')
        add(g,f'The seal color of guild {g} is',' '+color+'\n')
        add(g,f'In Veyra, what color is the seal of {g}?\nAnswer:', ' '+color+'\n')
        add(g,f'Veyra seals: {g} ->',' '+color+'\n')
        case('membership', f'Agent {a} belongs to the guild named', g)
        case('seal', f'The seal color of guild {g} is', color)
        case('reword_member', f'Which guild is {a} a member of in Veyra?\nAnswer:',g)
        case('reword_seal', f'What is the seal color for the Veyra guild {g}?\nAnswer:',color)
        case('chain',record,g+' | seal '+color)
        case('new_chain',f'Veyra register | member {a} | guild',g+' | seal '+color)
        case('direct',f'What color is the seal of the guild that {a} belongs to in Veyra?\nAnswer:',color)
        for name in (a,g):
            case('copy', f'Copy exactly: {name}\nCopy:',name)
            case('initial', f'The first letter of {name} is',name[0])
            case('other_fact', f'{name} has a cat named Toby. What is the cat called?\nAnswer:', 'Toby')
    return training,tests


def prepare():
    from chain_facts import questions
    general, text = inputs()
    old_lines = text.splitlines()
    offset = len(general)+2
    for name, shift in [('learned',0),('swapped',3)]:
        train, cases = world(shift)
        for field,q,answer in questions:
            cases.append(('prior',field,len(cases),'Answer with just the integer.\nQuestion: '+q+'\nAnswer:',str(answer)))
        raw = tokenize([r[3] for r in cases])
        lines = [old_lines[0]]
        for line in (1,offset):
            lines.append(old_lines[line].rsplit(' ',1)[0]+' '+str(len(general)+len(cases)))
            lines += old_lines[line+1:line+1+len(general)]
            lines += [' '.join(map(str,[len(ids),*ids,20])) for ids in raw]
        payload = '\n'.join(lines)+'\n'
        for key,data in [('train',train),('tests',general+cases),('input',payload)]:
            path = ROOT/(name+'.'+key)
            serialized = data if key=='input' else json.dumps(data, indent=2)
            if path.exists() and path.read_text()!=serialized:
                raise ValueError('frozen file changed')
            path.write_text(serialized)
    assert (ROOT/'learned.input').read_bytes()==(ROOT/'swapped.input').read_bytes()
    print('identical prompts',digest(ROOT/'learned.input'),len(cases)+len(general))


def infer(name):
    model = BASE if name=='original' else ROOT/(name+'.gguf')
    # This process receives only token IDs, lengths, generation limits and GGUF.
    with (ROOT/'learned.input').open('rb') as prompts:
        subprocess.run(['runs/general-01/capture',model,ROOT/(name+'.bin'),
                        ROOT/(name+'.txt'),'fp32'],stdin=prompts,check=True)
    print(name,digest(model),flush=True)


def grade():
    results = {}
    traces = {}
    for name in ['original','learned','swapped','protected','alternate']:
        key = 'swapped' if name in ('swapped','alternate') else 'learned'
        cases = json.loads((ROOT/(key+'.tests')).read_text())
        answers, states = read(ROOT,name,cases)
        traces[name] = states
        for m,mode in enumerate(['plain','shared']):
            for i,(kind,field,_,prompt,gold) in enumerate(cases):
                row = answers[m][i]
                if kind not in ('short','source','choice'):
                    row['correct'] = row['text'].split('\n')[0].strip().casefold()==gold.casefold()
                row['group'] = field if kind=='prior' else kind
                row['expected'] = gold
                row['prompt'] = prompt
        results[name] = answers
    stats = {}
    for name,answers in results.items():
        for m,mode in enumerate(['plain','shared']):
            baseline = results['original'][m]
            group = answers[m]
            def prior(i):
                if baseline[i]['expected']==group[i]['expected']:
                    return baseline[i]['correct']
                return baseline[i]['text'].partition('\n')[0].strip().casefold()==group[i]['expected'].casefold()
            report = {}
            for k in dict.fromkeys(r['group'] for r in group):
                ids = [i for i,r in enumerate(group) if r['group']==k]
                report[k] = dict(n=len(ids),passed=sum(group[i]['correct'] for i in ids),
                    gained=[i for i in ids if group[i]['correct'] and not prior(i)],
                    lost=[i for i in ids if prior(i) and not group[i]['correct']],
                    changed=[i for i in ids if group[i]['ids']!=baseline[i]['ids']],
                    identical_states=sum(int((traces[name][m,i]==traces['original'][m,i]).all()) for i in ids))
            stats[name+'.'+mode]=report
            print(name,mode,{k:(v['passed'],len(v['lost'])) for k,v in report.items()})
    for m,mode in enumerate(['plain','shared']):
        for left,right in [('learned','swapped'),('protected','alternate')]:
            for k in ['chain','new_chain','direct']:
                print(left,mode,k,'both worlds correct',sum(x['group']==k and x['correct'] and y['correct']
                      for x,y in zip(results[left][m],results[right][m])))
    for k,data in [('answers',results),('scores',stats)]:
        (ROOT/(k+'.json')).write_text(json.dumps(data,indent=2))


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('task',choices=['prepare','original','learned','swapped','protected','alternate','grade'])
    task=parser.parse_args().task
    if task=='prepare':
        prepare()
    elif task=='grade':
        grade()
    else:
        infer(task)
