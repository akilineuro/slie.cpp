from reuse_score import field,read,flag,root
from collections import Counter
import json

def answer(s):
    return dict(raw=(' '+s+'\n').encode().hex())


def test():
    tasks=read('test.json')
    assert len(tasks)==214 and len(set(read('prompts.json')))==214
    assert len(read('catalog.json'))==2048
    assert Counter(t['skill'] for t in read('train.json'))==dict(anchor=48,scope=48,slice=48,wrap=48,grid=128,bits=256)
    for t in tasks[150:]:
        if t['skill']=='bits':
            a,s,w=t['meta']
            assert flag(t,answer(f'({a} >> {s}) & ((1 << {w}) - 1)'))
            assert flag(t,answer(f'({a} & {((1<<w)-1)<<s}) >> {s}'))
            assert flag(t,answer(f'{2**w-1} & ({a} >> {s})'))
            for expr in [f'{a} >> {s}',f'{a} >> {s} & {w}',f'{a} >> {s+1} & {2**w-1}',f'other >> {s} & {2**w-1}','unknown()', '1 << 9000']:
                assert not flag(t,answer(expr))
        else:
            op,n,a,b,p=t['meta']
            assert flag(t,answer(f'{a} * {n} + {b}'))
            assert not flag(t,answer(f'{b} * {n} + {a}'))
    print('Task and offline scorer checks passed')


if __name__=='__main__':
    test()
