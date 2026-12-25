"""Post-hoc controls only. No answer from one prompt enters another."""
from recovery_score import *
from recovery_data import generate
import sys

def parts():
    for t in list(combined())[::4]:
        x=t['name']
        first,second,_=t['text'].split('"""')[1].split('. ',2)
        item=first.split()[-1]
        unit=first.split()[1]
        carrier=second.split()[1]
        for intro,question,op,b in [
            (first,f'How many {unit} units are needed to hold all {x} {item}, allowing a partial load?', 'ceil',t['a']),
            (first,f'How many full {unit} units can be made from {x} {item}?','full',t['a']),
            (second,f'How many {carrier}s are needed for {x} {unit} units, allowing a partial load?', 'ceil',t['b']),
            (second,f'How many slots are unoccupied when {x} {unit} units use the fewest possible {carrier}s?', 'pad',t['b']),
            (second,f'After filling as many complete {carrier}s as possible, how many of the {x} {unit} units remain?', 'left',t['b']),
            (first,f'How many {item} are in {x} full {unit} units?', 'scale',t['a'])]:
            doc=f'{intro}. {question} Input is 0 through 1024. Use integer arithmetic.'
            yield dict(name=x,op=op,block=b,text=f'def compute({x}: int) -> int:\n    """{doc}"""\n    return')

def measure():
    tasks=list(parts())
    unique=list(dict.fromkeys(t['text'] for t in tasks))
    print('distinct prompts',len(unique))
    result={}
    for tag,h in headers.items():
        path=root/f'parts.{tag}.json'
        if '--generate' in sys.argv:
            save(path,generate(models['repair'],h,unique))
        responses=dict(zip(unique,read(path),strict=True))
        good=hits('parts',tasks,[responses[t['text']] for t in tasks])[0]
        pairs=[4*i+j for i in range(24) for j,(a,b) in enumerate([(0,2),(0,3),(1,4),(1,5)])
               if 6*i+a in good and 6*i+b in good]
        unique_good={tasks[i]['text'] for i in good}
        print(tag,len(unique_good),len(pairs))
        result[tag]=dict(unique=len(unique),correct=len(unique_good),both=pairs,component_ids=sorted(good))
    save(root/'parts.json',result)

if __name__=='__main__':
    measure()
