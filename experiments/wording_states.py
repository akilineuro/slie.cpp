"""Teacher-forced training states only. New test templates are defined separately."""
from pathlib import Path
from bake_activation import PREFIX,CLI,MODEL,save,quote,BUILD
import subprocess
import sys

NAMES=[('books','folders'),('pipes','wires'),('flames','sparks'),('cans','cartons'),
       ('tables','benches'),('bears','wolves'),('pens','clips'),('cats','dogs'),
       ('stars','moons'),('keys','locks'),('pens','markers'),('tiles','bricks'),
       ('lamps','bulbs'),('cows','goats'),('coins','notes'),('dishes','napkins')]


def tasks():
    for i,(a,b) in enumerate(NAMES):
        k=2+i%8
        for template in range(3):
            whole,term=[
                (f'Combine {a} and {b} by addition, then multiply the combined amount by {k}.',
                 f'Compute {a} times {k} first, then add {b} once.'),
                (f'Find the total of {b} and {a} and multiply it by {k}.',
                 f'Multiply {a} by {k}, then add {b}.'),
                (f'Return {k} times the sum of {a} and {b}.',
                 f'Add {b} to {k} times {a}.')][template]
            for text,kind,answer in [(term,'factor',f' {a} *'),(term,'negative',f' {k} *'),
                                     (whole,'whole','')]:
                yield f'def calculate({a}: int, {b}: int) -> int:\n    """{text}"""\n    return',kind,answer
        for desc,answer in [(f'Return the product of {a} and {b}.',f' {a} *'),
                            (f'Subtract {b} from {a}. Multiply the difference by {k}.',f' {a} -'),
                            (f'Return the sum of {a} and {b}.',f' {a} +')]:
            yield f'def calculate({a}: int, {b}: int) -> int:\n    """{desc}"""\n    return','negative',answer


def collect(root,source=tasks):
    cache={'':[]}
    examples=[]
    for prompt,kind,tail in source():
        if tail not in cache:
            cache[tail]=list(map(int,subprocess.check_output([BUILD/'slie','tokenize',MODEL,tail]).split()))
        examples.append(dict(prompt=prompt,kind=kind,ids=cache[tail]))
    save(root/'training.json',examples)
    for tag,prefix in [('plain',''),('prefix',PREFIX)]:
        data='!'+quote(prefix)+'\n'+'\n'.join(quote(e['prompt'])+' '+quote('@'+' '.join(map(str,e['ids']))) for e in examples)
        with (root/f'{tag}.bin').open('xb') as f:
            subprocess.run([CLI,MODEL],input=data,text=True,stdout=f,check=True,timeout=300)


if __name__=='__main__':
    collect(Path(sys.argv[1]))
