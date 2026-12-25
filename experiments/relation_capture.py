"""Collect frozen Qwen activations before decoding. No labels in the trace process."""
from pathlib import Path
import json,subprocess,sys
from bake_activation import BUILD,MODEL,quote,PREFIX,save
from wording_states import NAMES
from context_sentinels import PROMPTS

PREV=Path('runs/paraphrase-gate-01')
GUARD=PREV/'guarded'


def prompt(a,b,text):
    return f'def calculate({a}: int, {b}: int) -> int:\n    """{text}"""\n    return'


def train():
    for i,(a,b) in enumerate(NAMES):
        k=2+i%8
        pairs=[
            (f'Each of {k} bins holds {a} and {b}. Find the total number of items.',
             f'Each of {k} bins holds {a}. There are {b} left outside. Count all items.'),
            (f'There are {k} trays with {a} and {b} on each tray. How many things in total?',
             f'There are {k} trays with {a} on each tray and {b} spare. How many things in total?'),
            (f'Count the items in {k} identical sets. One set includes {a} and {b}.',
             f'Count the items in {k} identical sets of {a} plus {b} extra items.'),
            (f'In {k} bags, count {a} per bag and {b} per bag. Find the total.',
             f'In {k} bags, count {a} per bag and {b} in total. Find the total.'),
            (f'Multiply the sum of {a} and {b} by {k}.',
             f'Multiply {a} by {k} and add {b}.')]
        for whole,one in pairs:
            yield [1,prompt(a,b,whole)]
            yield [-1,prompt(a,b,one)]
        for s in [f'Count all objects in one bin containing {a} and {b}.',
                  f'Subtract {b} from {a}. Multiply the result by {k}.',
                  f'Each of {k} bins holds {a}. Remove {b} items from the total.',
                  f'Return the product of {a} and {b}.']:
            yield [0,prompt(a,b,s)]


def capture(out,prompts,tags=('plain','prefix')):
    out.mkdir()
    save(out/'prompts.json',prompts)
    for tag in tags:
        data='\n'.join(map(quote,[PREFIX if tag=='prefix' else '',*prompts]))
        with (out/f'{tag}.bin').open('xb') as f:
            subprocess.run([BUILD/'slie-relationship-trace',MODEL],input=data,text=True,stdout=f,check=True,timeout=500)
            assert f.tell()==len(prompts)*24*3*896*4
        print(out,tag,flush=True)


if __name__=='__main__':
    root=Path(sys.argv[1])
    rows=list(train())
    save(root/'labels.json',[t[0] for t in rows])
    capture(root/'train',[t[1] for t in rows])
    for name in ['unseen','check','final']:
        plan=json.loads((PREV/name/'plan.json').read_text())
        capture(root/name,[t[-1] for t in plan['tasks']])
    capture(root/'other',PROMPTS,('plain',))
    for name in ['fresh','replay']:
        rows=json.loads((PREV/f'guarded/replay/{name}.prefix.json').read_text())
        capture(root/name,[r['task'][-1] for r in rows],('prefix',) if name=='replay' else ('plain','prefix'))
