"""One prompt per task, with the entire body left to Qwen."""
from chain_data import root as prior,plan,headers,read,save,Path,sha256,sign,archive,held
from chain_facts import questions
root=Path('runs/steps-01')
models={'before':prior/'guard.gguf','after':root/'steps.gguf'}

def body(t):
    return f"    step = {t['name']} {sign[t['first']]} {t['a']}\n    return step {sign[t['second']]} {t['b']}\n\n"

def prompt(t):
    assert t['text'].endswith('    return')
    return t['text'][:-10].replace('Use integer arithmetic.', 'Use integer arithmetic. Store the first result in a local variable, then return the final result.')

def data():
    banks=plan()
    fresh=[]
    for a,b in [(15,4),(22,7),(27,8),(31,6)]:
        for x in ('amount','extent'):
            for unit in ('gears','ribbons','tickets'):
                for first,second in sorted(held):
                    q=dict(full=f'Make complete packets of {a} from {x} {unit}. For every {b} packets, ship a crate. How many complete packets remain unshipped?',
                           left=f'Pack {x} {unit} into lots of {a}. Each loose item outside a full lot earns {b} credits. How many credits are earned?',
                           scale=f'Each of {x} kits contains {a} {unit}. Regroup all the {unit} into bundles of {b}. How many complete bundles can be made?')[first]
                    fresh.append(dict(name=x,a=a,b=b,first=first,second=second,
                        text=f'def compute({x}: int) -> int:\n    """{q} Input is 0 through 1024. Use integer arithmetic."""\n    return'))
    banks['fresh_pairs']=fresh
    return banks

def facts():
    return ['Answer with just the integer.\nQuestion: '+q+'\nAnswer:' for _,q,_ in questions]

if __name__=='__main__':
    root.mkdir()
    save(root/'plan.json',data())
    print(sha256((root/'plan.json').read_bytes()).hexdigest())
