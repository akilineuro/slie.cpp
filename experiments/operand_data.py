"""Hold quantities fixed while permuting their mention order, role and distractors."""
from quantity_roles import (root as previous,prior,old,headers,read,save,Path,sha256,prompt,
                            body,generate,historical,product,sys)
root=Path('runs/operands-01')
models={'before':previous/'roles.gguf','after':root/'operands.gguf'}
pairs=[('full','left'),('left','scale'),('scale','full')]
training=[('cards','pack',12,35),('beads','bag',16,24),('bottles','case',17,29),('tiles','stack',31,14)]
testing=[('photographs','album',23,14),('muffins','tray',26,17)]

def example(domain,role,op,wording,reverse,noise,test):
    item,box,a,b=domain
    if role: a,b=b,a
    x='extent' if domain in (testing[1],training[1],training[3]) else 'amount'
    p,q=pairs[op]
    plural=box+'s'
    if test:
        cap=[f'A full {box} contains exactly {a} {item}.',f'It takes {a} {item} to fill one {box}.'][wording]
        other=[dict(left=f'One shipment takes {b} full {plural}.',
                    scale=f'Each loose item sells for {b} cents.',
                    full=f'A display needs {b} {item}.'),
               dict(left=f'Only lots of {b} full {plural} can be shipped.',
                    scale=f'The price per unpacked item is {b} cents.',
                    full=f'Every display requires exactly {b} {item}.')][wording][q]
        ask=[dict(full=f'Use {x} {item} to fill as many {plural} as possible. How many full {plural} remain after sending all possible shipments?',
                  left=f'Fit {x} {item} into as many full {plural} as possible. How much in cents will the leftover items sell for?',
                  scale=f'Empty {x} full {plural}. How many complete displays can be assembled from their contents?'),
             dict(full=f'Out of {x} {item}, set aside any loose ones. After shipping all possible lots, count the complete {plural} still here.',
                  left=f'With {x} {item}, sell only those outside the maximum number of complete {plural}. Find the revenue in cents.',
                  scale=f'The contents of {x} filled {plural} are pooled. Count the displays that can be finished.')][wording][p]
        ref=[None,19,32][noise]
        extra=(f'The order number is {ref}.' if op!=2 else f'The store has {ref} employees.')
    else:
        cap=[f'Each {box} holds {a} {item}.',f'There are {a} {item} in a full {box}.'][wording]
        other=[dict(left=f'A crate holds {b} {plural}.',scale=f'One loose item earns {b} points.',full=f'A set contains {b} {item}.'),
               dict(left=f'We load {plural} into crates in groups of {b}.',scale=f'The reward per leftover item is {b} points.',full=f'Each set uses {b} {item}.')][wording][q]
        ask=[dict(full=f'From {x} {item}, form full {plural}. How many full {plural} remain after filling as many crates as possible?',
                  left=f'Pack {x} {item} into as many complete {plural} as possible. How many points do the loose items earn?',
                  scale=f'Use the contents of {x} full {plural}. How many full sets can be made?'),
             dict(full=f'Make as many complete {plural} as possible from {x} {item}. Count the full {plural} left outside complete crates.',
                  left=f'Only items outside full {plural} earn points. Group {x} {item} into the maximum number of full {plural}. Return the total points.',
                  scale=f'Combine the {item} in {x} complete {plural}. Count the sets you can finish.')][wording][p]
        ref=[None,13,27][noise]
        extra=f'Reference {ref}.' if op!=2 else f'There are {ref} workers.'
    statements=[other,cap] if reverse else [cap,other]
    if ref is not None: statements.insert(op,extra)
    question=' '.join(statements+[ask])
    text=f'def compute({x}: int) -> int:\n    """{question} Input is 0 through 1024. Use integer arithmetic."""\n    return'
    return dict(name=x,a=a,b=b,first=p,second=q,ref=ref,wording=wording,reverse=reverse,role=role,domain=item,text=text)

def plan():
    return {k:[example(d,r,o,w,v,n,k=='test') for d,o,r,w,v,n in product(domains,range(3),range(2),range(2),range(2),range(3))]
            for k,domains in [('train',training),('test',testing)]}

def history():
    controls=read(prior/'controls.json')
    roles=read(previous/'plan.json')
    return {**{key:([prompt(t) for t in rows],3) for key,rows in {**roles,'control':controls}.items()},**historical()}

def decode(stage):
    tasks={'unseen':([prompt(t) for t in plan()['test']],3)}
    if stage=='after':
        tasks['training']=([prompt(t) for t in plan()['train']],3)
        assert tasks.keys().isdisjoint(history())
        tasks.update(history())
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
