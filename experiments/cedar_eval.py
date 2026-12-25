"""Restarted free generation and paired offline grading. No retrieval or answer filtering."""
import json,subprocess,sys
from pathlib import Path
from cedar_trace import ROOT,PREVIOUS,BASE
from general_report import read
from retention_trace import tokenize


def cases():
    old=json.loads((PREVIOUS/'learned.tests').read_text())
    repeat=json.loads((PREVIOUS/'protected.fresh').read_text())
    new=[[k,k,i,p,g] for i,(k,p,g) in enumerate(json.loads((ROOT/'heldout.json').read_text()))]
    return old,repeat,new


def panels(stage):
    old,repeat,new=cases()
    all_rows=dict(old=old,repeat=repeat,new=new)
    for level,key,folder in [(1,'independent','calibrated'),(2,'unseen','replay')]:
        if stage>=level:
            data=json.loads((ROOT/folder/(key+'.json')).read_text())
            all_rows[key]=[[k,k,i,p,g] for i,(k,p,g) in enumerate(data)]
    return all_rows


def locations(panel,stage):
    folder=ROOT if panel=='old' else ROOT/panel
    original={'old':PREVIOUS,'repeat':PREVIOUS/'fresh'}.get(panel,folder)
    paths={'original':(original,'original')}
    if panel not in ('independent','unseen'):
        paths.update(protected=(original,'protected'),context=(folder,'context'))
    for level,name in enumerate(['calibrated','replay'],1):
        if stage>=level and (panel!='unseen' or level==2):
            paths[name]=(ROOT/name,'context') if panel=='old' else (folder,name)
    return paths


def infer(stage):
    prefix=tokenize([Path('runs/relations-01/prefix.txt').read_text()])[0]
    name=['context','calibrated','replay'][stage]
    model=(ROOT if not stage else ROOT/name)/'context.gguf'
    for folder,rows in reversed(list(panels(stage).items())):
        if folder=='old':
            continue
        models={}
        if folder==['new','independent','unseen'][stage]:
            models['original']=BASE
            if not stage:
                models['protected']=PREVIOUS/'protected.gguf'
        models[name]=model
        dest=ROOT/folder
        dest.mkdir(exist_ok=True)
        queries=tokenize([r[3] for r in rows])
        lines=['2 32 33']
        for ctx in ([],prefix):
            lines.append(' '.join(map(str,[len(ctx),*ctx,len(queries)])))
            lines.extend(' '.join(map(str,[len(x),*x,20])) for x in queries)
        for label,path in models.items():
            print(folder,label,flush=True)
            subprocess.run(['runs/general-01/capture',path,dest/(label+'.bin'),dest/(label+'.txt'),'fp32'],
                           input='\n'.join(lines)+'\n',text=True,check=True)


def grade(stage):
    stats={}
    results={}
    for panel,rows in panels(stage).items():
        results[panel]={}
        for name,(source,label) in locations(panel,stage).items():
            answers,states=read(source,label,rows)
            if name=='original':
                original,ref=answers,states
            results[panel][name]=answers
            for m,mode in enumerate(['plain','shared']):
                stats[panel,name,mode]={}
                for i,(kind,field,_,prompt,gold) in enumerate(rows):
                    r=answers[m][i]
                    if kind not in ('choice','short','source'):
                        value=r['text'].partition('\n')[0].strip()
                        r['correct']=value==gold if kind=='spelling' else value.casefold()==gold.casefold()
                    key=field if kind=='prior' else kind
                    r.update(prompt=prompt,expected=gold,group=key)
                    b=original[m][i]
                    s=stats[panel,name,mode].setdefault(key,dict(n=0,passed=0,lost=[],gained=[],changed=[],same=0))
                    s['n']+=1
                    s['passed']+=r['correct']
                    if r['correct']!=b['correct']:
                        s['gained' if r['correct'] else 'lost'].append(i)
                    if b['ids']!=r['ids']:
                        s['changed'].append(i)
                    s['same']+=int((states[m,i]==ref[m,i]).all())
                print(panel,name,mode,' '.join(k+'='+str(v['passed'])+'(-'+str(len(v['lost']))+')'
                      for k,v in stats[panel,name,mode].items()))
    (ROOT/'scores.json').write_text(json.dumps({'.'.join(k):v for k,v in stats.items()},indent=2))
    (ROOT/'answers.json').write_text(json.dumps(results,indent=2))


if __name__=='__main__':
    {'infer':infer,'grade':grade}[sys.argv[1]](2 if '--replay' in sys.argv else int('--calibrated' in sys.argv))
