"""One greedy generation per prompt and context. Grade saved answers offline."""
import sys
from bake_heads_eval import generate,read,save,Path

root=Path('runs/retention-01')
source=Path('runs/granular-01')
def evaluate(name,fresh):
    tasks=read(root/'fresh.json' if fresh else source/'test.json')
    folder=root if fresh else source
    stem='fresh.' if fresh else ''
    model=(source if name in ('start','example5') else root)/(name+'.gguf')
    for tag,header in [('plain',''),('catalog',Path('runs/relations-01/prefix.txt').read_text())]:
        def file(n):
            return stem+n+'.'+tag+'.json'
        path=root/file(name)
        if not path.exists():
            save(path,generate(model,header,[t['text'] for t in tasks]))
        from reuse_score import flag
        def flags(p):
            return {i for i,(t,r) in enumerate(zip(tasks,read(p),strict=True)) if flag(t,r)}
        result=flags(path)
        print(name,tag,flush=True)
        for group in (['scope','wrap','grid','bits'] if fresh else ['old','python','grid','bits']):
            ids={i for i,t in enumerate(tasks) if t['skill']==group or
                 (group=='old' and t['skill'] not in ('python','grid','bits'))}
            print(group,len(result&ids),end=' ')
            for base in ('start','example5'):
                if (folder/file(base)).exists():
                    b=flags(folder/file(base))&ids
                    print(base,len(b),'lost',sorted(b-result),'won',sorted((result&ids)-b),end=' ')
            print(flush=True)

if __name__=='__main__':
    for name in sys.argv[2:]:
        evaluate(name,sys.argv[1]=='fresh')
