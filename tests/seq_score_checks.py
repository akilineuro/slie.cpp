"""Verify bounded evaluation, task separation and generated reference labels."""
from seq_score import grade,read,wrap
from seq_report import matches
from collections import Counter


def answer(x):
    return dict(raw=(' '+x+'\n').encode().hex())


def test():
    data=read('test.json')
    assert Counter(t['skill'] for t in data)==dict(scope=32,controls=32,books=2,python=20,slice=32,wrap=32)
    for source in ['train.json','wide.json']:
        train=read(source)
        assert not {r['text'] for r in train}&{r['text'] for r in data}
    for t in data:
        m=t['meta']
        if t['skill']=='wrap':
            sign,k,a,b=m
            assert grade(t,answer(f'({a} {sign} {b}) % {k}'))
            assert grade(t,answer(f'({a} {sign} {b} + {k}) % {k}'))
            assert not grade(t,answer(f'{a} {sign} {b} % {k}'))
            assert not grade(t,answer(f'({a} {sign} {b}) % {k+1}'))
        elif t['skill']=='slice':
            op,step,a,b=m
            seq=[f'{a}[:{b}]',f'{a}[len({a})-{b}:]',f'{a}[{b}:]',f'{a}[:len({a})-{b}]'][op]
            assert grade(t,answer(seq+f'[::{step}]'))
            assert not grade(t,answer(seq))
        if t['skill']!='python':
            assert not grade(t,answer('unknown()'))
    assert matches(data[67],'values[-1]')
    assert not matches(data[67],'values[-1:]')
    assert matches(data[79],'(f - 32) * 5 / 9')
    assert not matches(data[79],'(f - 32) * (5 / 99)')
    print('Scoring and split checks passed')


if __name__=='__main__':
    test()
