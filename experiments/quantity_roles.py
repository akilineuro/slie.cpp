"""Cross the two quantity relationships, keeping the numbers and topic fixed."""
from steps_data import root as old,prior,headers,read,save,Path,sha256,archive,body,prompt,facts
from bake_heads_eval import generate
from itertools import product
import sys

root=Path('runs/roles-01')
models={'before':old/'steps.gguf','after':root/'roles.gguf'}
ops=('full','left','scale')
train_domains=[('oranges','baskets','truck'),('screws','bags','crate'),('students','teams','bus'),
               ('cards','packs','case'),('trees','rows','field'),('files','folders','disk')]
test_domains=[('pencils','boxes','carton'),('candles','trays','pallet'),('parcels','carts','van')]

def task(domain,x,a,b,p,q,style):
    unit,groups,container=domain
    if style==0:
        intro=f'{groups.capitalize()} hold {a} {unit} each.'
        source=dict(full=f'From {x} {unit}, count only the full {groups}.',
                    left=f'From {x} {unit}, count only the loose {unit} after filling as many {groups} as possible.',
                    scale=f'Count the {unit} in {x} full {groups}.')[p]
        target=dict(full=f'How many complete loads of {b} can be formed from that count?',
                    left=f'How many remain when that count is split into lots of {b}?',
                    scale=f'Each one counted earns {b} credits. What is the total award?')[q]
    elif style==1:
        intro=f'It takes {a} {unit} to fill one of the {groups}.'
        source=dict(full=f'Using {x} {unit}, award one ticket per completed group.',
                    left=f'Using {x} {unit}, award one ticket per leftover item outside complete groups.',
                    scale=f'Given {x} complete groups, award one ticket per item inside them.')[p]
        target=dict(full=f'How many entire lots of {b} tickets can be redeemed?',
                    left=f'If tickets are redeemed in blocks of {b}, how many tickets remain?',
                    scale=f'Every ticket is worth {b} points. What score is earned?')[q]
    elif style==2:
        intro=f'A batch consists of {a} {unit}.'
        source=dict(full=f'Form batches from {x} {unit}. Only full batches qualify, each as one entry.',
                    left=f'Form as many batches as possible from {x} {unit}. Only items outside batches qualify, each as one entry.',
                    scale=f'All the {unit} in {x} batches qualify, each as one entry.')[p]
        target=dict(full=f'What is the number of full pages if a page holds {b} entries?',
                    left=f'After writing every complete page of {b} entries, how many entries await printing?',
                    scale=f'What is the cost if each entry costs {b} cents?')[q]
    else:
        intro=f'The capacity of each of the {groups} is {a} {unit}.'
        name=groups if p=='full' else unit
        source=dict(full=f'With {x} {unit}, dispatch as many full {groups} as possible and leave the rest behind.',
                    left=f'With {x} {unit}, dispatch only those {unit} left after setting aside all possible full groups.',
                    scale=f'Dispatch all the {unit} from {x} groups filled to capacity.')[p]
        target=dict(full=f'If one {container} accommodates {b} {name}, how many such containers can the dispatched {name} fill completely?',
                    left=f'After routing the dispatched {name} in sets of {b}, how many dispatched {name} are outside a set?',
                    scale=f'What is the fee in cents for the dispatched {name} at {b} cents apiece?')[q]
    text=f'def compute({x}: int) -> int:\n    """{intro} {source} {target} Input is 0 through 1024. Use integer arithmetic."""\n    return'
    return dict(a=a,b=b,name=x,first=p,second=q,style=style,text=text)

def plan():
    banks={}
    for bank in ('train','transfer','stories'):
        training=bank=='train'
        domains=train_domains if training else test_domains
        nums=[(17,5),(23,11),(26,9),(34,12)] if training else [(19,7),(32,13)]
        rows=[]
        for i,d in enumerate(domains):
            for j,(a,b) in enumerate(nums):
                for h,x in enumerate(('amount','extent')):
                    style=(i+j+h)%2 if training else (2 if bank=='transfer' else 3)
                    rows.extend(task(d,x,a,b,p,q,style) for p,q in product(ops,repeat=2))
        banks[bank]=rows
    return banks

def historical():
    banks=read(old/'plan.json')
    return {**{'body.'+k:([prompt(t) for t in ts],3) for k,ts in banks.items()},
            **{'single_'+k:([t['text'] for t in ts],1) for k,ts in banks.items()},
            'facts':(facts(),1),**{k:([t['text'] for t in ts],1) for k,ts in archive().items()}}

def decode(stage):
    tasks={k:([prompt(t) for t in rows],3) for k,rows in read(root/'plan.json').items()}
    if stage=='after':
        tasks.update(historical())
    for key,(texts,n) in tasks.items():
        for tag,h in headers.items():
            dest=root/f'{stage}.{key}.{tag}.json'
            save(dest,generate(models[stage],h,texts,lines=n))
            print(dest,flush=True)
if __name__=='__main__':
    for arg in sys.argv[1:]:
        if arg=='freeze':
            root.mkdir()
            save(root/'plan.json',plan())
            print(sha256((root/'plan.json').read_bytes()).hexdigest(),flush=True)
        else:
            decode(arg)
