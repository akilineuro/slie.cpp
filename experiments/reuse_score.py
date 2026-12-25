"""Post-generation comparison. Expressions are parsed but never executed."""
import ast,json
from pathlib import Path
from seq_score import grade,line
from seq_report import matches

root=Path('runs/reuse-01')
prev=Path('runs/sequence-guard-01')


def read(file):
    return json.loads((root/file).read_text())


def field(raw,meta):
    # Canonicalize shifted/masked bits of a nonnegative arbitrary-width integer.
    name,offset,width=meta
    s,sep,_=raw.partition(b'\n')
    if not sep or not s.startswith(b' ') or len(s)>256:
        return False
    def const(t):
        if isinstance(t,ast.Constant) and type(t.value)==int and 0<=t.value<2**64:
            return t.value
        if isinstance(t,ast.BinOp):
            a,b=const(t.left),const(t.right)
            if isinstance(t.op,ast.LShift) and b<64:
                return a<<b
            if isinstance(t.op,ast.Sub) and a>=b:
                return a-b
            if isinstance(t.op,ast.Pow) and a==2 and b<=64:
                return 1<<b
        raise ValueError

    def parse(t):
        if isinstance(t,ast.Name) and t.id==name:
            return 0,-1
        if isinstance(t,ast.BinOp):
            if isinstance(t.op,ast.RShift):
                shift,mask=parse(t.left)
                n=const(t.right)
                if n>64:
                    raise ValueError
                return shift+n,mask>>n
            if isinstance(t.op,ast.BitAnd):
                try:
                    shift,mask=parse(t.left)
                    return shift,mask&const(t.right)
                except ValueError:
                    shift,mask=parse(t.right)
                    return shift,mask&const(t.left)
        raise ValueError
    try:
        tree=ast.parse(s.strip().decode('ascii'),mode='eval')
        return len(list(ast.walk(tree)))<=48 and parse(tree.body)==(offset,(1<<width)-1)
    except (ValueError,SyntaxError,RecursionError):
        return False


def flag(t,r):
    if t['skill']=='bits':
        return field(bytes.fromhex(r['raw']),t['meta'])
    if t['skill']=='python':
        return matches(t,line(r))
    return grade(t,r)


def compare(old,now,ids):
    return dict(n=len(ids),before=sum(old[i] for i in ids),after=sum(now[i] for i in ids),
                lost=[i for i in ids if old[i] and not now[i]],gained=[i for i in ids if now[i] and not old[i]])


def summarize(root=root,names=['start','reuse4','reuse5','locked4','locked5','free4','free5','half4','half5','bitsOnly']):
    def read(file):
        return json.loads((root/file).read_text())
    tests=read('test.json')
    assert [t['text'] for t in tests]==read('prompts.json')
    assert not set(read('prompts.json'))&{t['text'] for t in read('train.json')}
    groups={k:[i for i,t in enumerate(tests) if t['skill']==k] for k in ['scope','slice','wrap','controls','books','python','grid','bits']}
    groups['old']=[i for i in range(150) if tests[i]['skill']!='python']
    results={}
    for tag in ['plain','catalog']:
        outputs={}
        for name in names:
            file=f'{name}.{tag}.json'
            if not (root/file).exists():
                continue
            answers=read(file)
            if name=='start':
                assert answers[:150]==json.loads((prev/f'guard3.{tag}.json').read_text())
            flags=[flag(t,r) for t,r in zip(tests,answers,strict=True)]
            outputs[name]=flags
            d={k:compare(outputs['start'],flags,ids) for k,ids in groups.items()}
            for skill in ('grid','bits'):
                ids=groups[skill]
                assert len(ids)==32
                d[skill]['pairs']=sum(flags[i] and flags[j] for i,j in zip(ids[::2],ids[1::2]))
            if name.endswith('5'):
                d['grid_retention']=compare(outputs[name[:-1]+'4'],flags,groups['grid'])
            print(tag,name,*[d[k]['after'] for k in ('scope','slice','wrap','controls','books','python','grid','bits')],
                  'old',d['old']['after'],'loss',d['old']['lost'],'grid lost',d.get('grid_retention',{}).get('lost'))
            results[name+'.'+tag]=dict(groups=d,flags=flags)
    (root/'scores.json').write_text(json.dumps(results,indent=2))


if __name__=='__main__':
    summarize()
