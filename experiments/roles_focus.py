"""One follow-up rehearsal for multiply-then-divide, with new operand pairs."""
from roles_capture import *
from steps_fit import project
from chain_fit import run

focus=root/'focused'

def practice():
    for a,b in [(12,7),(13,6),(16,3),(21,4),(24,5),(29,9),(31,6),(32,7)]:
        for x,unit in product(('amount','extent'),('cards','tokens')):
            q=f'First give {a} points for each of {x} {unit}. Then count full groups of {b} from the first result. Return the final number.'
            yield dict(a=a,b=b,name=x,first='scale',second='full',
                       text=f'def compute({x}: int) -> int:\n    """{q} Input is 0 through 1024. Use integer arithmetic."""\n    return')

def train(*,root=root,focus=focus,models=models,practice=practice,plan=plan,strength=3.,filename="roles.gguf"):
    focus.mkdir()
    examples=list(practice())
    save(focus/'practice.json',examples)
    forbidden={prompt(t) for r in plan().values() for t in r}
    forbidden.update(prompt(t) for t in read(prior/'controls.json'))
    assert not forbidden&{prompt(t) for t in examples}
    meta,d=features('fit',root)
    ids=meta['ids']
    xs=tokenize([prompt(t) for t in examples])
    ys=tokenize([body(t) for t in examples])
    assert set(sum(ys,[]))<=set(ids)
    with (focus/'practice.in').open('x') as f:
        print(len(ids),*ids,file=f)
        for h in headers.values():
            prefix=tokenize([h])[0] if h else []
            print(len(prefix),*prefix,len(xs),file=f)
            for x,y in zip(xs,ys,strict=True):
                print(len(x),*x,len(y),*y,file=f)
    with (focus/'practice.in').open() as f:
        subprocess.check_call([prior/'capture',models['after'],focus/'practice.bin'],stdin=f)
    new=np.fromfile(focus/'practice.bin','<f4').reshape(-1,903+len(ids))
    for m,rows in enumerate(meta['rows']):
        new[new[:,0]==m,1]+=len(rows)
        for r in rows:
            if r[0]=='train':r[0]='learned'
        rows.extend(('train',i,y) for i,y in enumerate(ys))
    weights=[]
    with models['after'].open('rb') as f:
        for off in read(root/'audit.json')['offsets']:
            f.seek(off)
            w=np.frombuffer(f.read(952),dtype)
            weights.append((w['q']*w['s'][:,None].astype('f')).ravel())
    k=len(ids)
    d[:,6:6+k]=d[:,-896:]@np.array(weights).T
    target=np.array([ids.index(v) if v in ids else k for v in d[:,3]])
    assert np.all(d[:,6:7+k].argmax(1)==target)
    d[:,5]=d[np.arange(len(d)),6+target]
    d[:,4]=d[:,3]
    save(focus/'fit.json',meta)
    np.concatenate([d,new]).tofile(focus/'fit.bin')
    def solve(x,z,t,train,q,scales):
        return project(x,z,t,train,q,scales,margin=np.where(train,strength,.38))
    run(focus,dict(before=models['after'],after=focus/filename),solve)

def check():
    texts=[prompt(t) for t in read(prior/'controls.json')]
    from steps_score import grade_body
    for tag,h in headers.items():
        rec=generate(focus/'roles.gguf',h,texts,lines=3)
        save(focus/f'after.control.{tag}.json',rec)
        good={i for i,(t,r) in enumerate(zip(read(prior/'controls.json'),rec,strict=True)) if grade_body(t,bytes.fromhex(r['raw']))['uses_variable']}
        original=set(read(root/'control.json')[tag]['uses_variable']['before'])
        print(tag,len(good),'dropped',sorted(original-good),flush=True)

if __name__=='__main__':
    train()
    check()
