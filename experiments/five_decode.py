"""Only text reaches native inference. Archive one greedy first line."""
from bake_heads_eval import Path,read,save,generate
from five_data import root,prior,models,headers
import sys

def panels():
    return {'test':read(root/'plan.json')['test'],'five':read(prior/'neighbors.json')['test'],
            'earlier':read(Path('runs/granular-01/test.json')),'fresh':read(prior/'plan.json')['fresh'],
            'variable':[dict(text=t[-1]) for t in read(prior/'variable.json')],
            'legacy':read(prior/'legacy.json')}

if __name__=='__main__':
    for name in sys.argv[1:]:
        for panel,tasks in panels().items():
            if panel!='test' and name!='student':
                continue
            for tag,h in headers.items():
                path=root/f'{name}.{panel}.{tag}.json'
                save(path,generate(models[name],h,[t['text'] for t in tasks]))
                print(path,flush=True)
