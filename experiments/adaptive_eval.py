"""Direct generation on the original panel and a new paired transfer bank."""
from bake_heads_eval import generate, Path, read, save
import sys

root=Path('runs/adaptive-01')
source=Path('runs/granular-01')
strict=Path('runs/contrast-01')
models={'start':source,'example5':source,'contrast5':strict,'adaptive4':root,'adaptive5':root}

def fresh():
    def code(fn,args,doc):
        return f'def {fn}({args}) -> int:\n    """{doc}"""\n    return'
    for j,n in enumerate([37,82,154,237,49,63,145,227]):
        a,b=[('mugs','saucers'),('maps','charts'),('pens','rulers'),('bolts','washers')][j%4]
        for each in [True,False]:
            how='in every bundle' if each else 'in total outside the bundles'
            p=code('calculate',f'{a}: int, {b}: int',f'Combine {n} bundles containing {a} apiece with {b} {how}. Count all objects.')
            yield 'scope',p,[0 if each else 2,n,a,b,p]
        a,b=[('spot','travel'),('idx','step'),('cursor','gap'),('base','distance')][j%4]
        for sign,way in [('+','forward'),('-','backward')]:
            p=code('wrap',f'{a}: int, {b}: int',f'On a circular track numbered 0 through {n-1}, start at {a} and go {way} by {b}. The track length is {n}.')
            yield 'wrap',p,[sign,n,a,b]
        a,b=[('marks','length'),('events','limit'),('sizes','width'),('levels','count')][j%4]
        step=2+j
        for op,side in [(2,'first'),(3,'last')]:
            p=f'def sample({a}: list, {b}: int) -> list:\n    """Remove the {side} {b} elements of {a}. Starting at the beginning of what remains, sample with stride {step}."""\n    return'
            yield 'slice',p,[op,step,a,b]
        a,b=[('ypos','xpos'),('level','slot'),('ri','ci'),('vpos','hpos')][j%4]
        for order,i,k in [('row',a,b),('column',b,a)]:
            p=code('flatten',f'{a}: int, {b}: int',f'Convert zero-based coordinates (row {a}, column {b}) to a {order}-major offset in a square matrix with {n} rows.')
            yield 'grid',p,[2,n,i,k,p]
        a=['header','datum','chunk','status'][j%4]
        for width in [5,7]:
            off=j+9
            p=code('extract',f'{a}: int',f'Return the unsigned {width}-bit field of {a} starting at bit {off}. Number bits from zero at the least significant end.')
            yield 'bits',p,[a,off,width]

def prepare():
    tasks=[dict(skill=s,text=p,meta=m) for s,p,m in fresh()]
    prompts={t['text'] for t in tasks}
    assert len(prompts)==len(tasks)==80
    for f in (source/'test.json',source/'train.json',root/'pairs.json',strict/'fresh.json',
              Path('runs/sequence-guard-01/train.json'),Path('runs/retention-01/fresh.json')):
        assert prompts.isdisjoint(t['text'] for t in read(f))
    save(root/'fresh.json',tasks)

def path(panel,name,tag):
    if panel=='original':
        return models[name]/f'{name}.{tag}.json'
    return root/f'fresh.{name}.{tag}.json'

def decode(name):
    for panel in (['original','fresh'] if models[name]==root else ['fresh']):
        tasks=read(source/'test.json' if panel=='original' else root/'fresh.json')
        for tag,h in [('plain',''),('catalog',Path('runs/relations-01/prefix.txt').read_text())]:
            out=path(panel,name,tag)
            save(out,generate(models[name]/f'{name}.gguf',h,[r['text'] for r in tasks]))
            print(out,flush=True)

if __name__=='__main__':
    for arg in sys.argv[1:]:
        prepare() if arg=='prepare' else decode(arg)
