"""Each exact number appears equally often in the two real roles and as noise."""
from operand_data import *
from roles_focus import train
from itertools import permutations
focus=root/'rotation'
def practice():
    for i,(unit,box,_,_) in enumerate(training):
        triple=[(12,25,31),(16,21,34),(15,27,36),(13,24,37)][i]
        for op,reverse in product(range(3),range(2)):
            for a,b,noise in permutations(triple):
                t=example((unit,box,a,b),0,op,(op+i)%2,reverse,0,False)
                t['name']=('amount','extent')[i%2]
                text=t['text'].replace('amount',t['name'])
                extra=[f'Job number {noise}.',f'The workshop has {noise} machines.',f'Label {noise}.'][op]
                doc=text.split('"""')[1].split('. ',2)
                doc.insert((i+op+reverse)%3,extra[:-1])
                t.update(ref=noise,text=text.split('"""')[0]+'"""'+'. '.join(doc)+'"""\n    return')
                yield t

def run():
    train(root=root,focus=focus,models=models,practice=practice,plan=plan,strength=1.3,filename='operands.gguf')
    for tag,h in headers.items():
        save(focus/f'after.unseen.{tag}.json',generate(focus/'operands.gguf',h,[prompt(t) for t in plan()['test']],lines=3))
        print(tag,flush=True)

if __name__=='__main__':
    run()
