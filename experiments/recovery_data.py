"""Freeze new two-stage integer problems independently of the repair data."""
from meaning_data import root as before, parent, headers, read, save, Path, sha256, historical
from bake_heads_eval import generate
import sys

root=Path('runs/recovery-01')
models={'base':Path('models/qwen.gguf'),'parent':parent/'student.gguf','before':before/'candidate.gguf','repair':root/'repair.gguf'}

def combined():
    for item,pack,carrier in [('books','box','truck'),('vials','rack','cabinet'),('tiles','bundle','crate')]:
        for a,b in [(12,5),(7,4),(9,8),(23,6)]:
            for name in ('amount','extent'):
                for op,question in [
                    ('ceilceil',f'Pack all {name} {item}, allowing partial loads. What is the minimum number of {carrier}s needed?'),
                    ('ceilpad',f'Pack all {name} {item} into the fewest {pack} units. How many {pack} slots stay vacant in the minimum fleet of {carrier}s?'),
                    ('fullleft',f'Use {name} {item} to make only full {pack} units. After loading as many complete {carrier}s as possible, how many full {pack} units remain?'),
                    ('fullscale',f'From {name} {item}, load only completely full {pack} units. How many {item} are in those full units?')]:
                    intro=f'One {pack} holds {a} {item}. One {carrier} holds {b} {pack} units.'
                    doc=f'{intro} {question} Input is 0 through 1024. Use integer arithmetic.'
                    yield dict(a=a,b=b,name=name,op=op,text=f'def compute({name}: int) -> int:\n    """{doc}"""\n    return')

def panels():
    return dict(new=read(before/'plan.json')['test'],**historical())

def decode(name):
    for panel,rows in {'combo':read(root/'combo.json'),**(panels() if name=='repair' else {})}.items():
        for tag,h in headers.items():
            path=root/f'{name}.{panel}.{tag}.json'
            save(path,generate(models[name],h,[r['text'] for r in rows]))
            print(path,flush=True)

if __name__=='__main__':
    if 'freeze' in sys.argv:
        root.mkdir()
        save(root/'combo.json',list(combined()))
        print(sha256((root/'combo.json').read_bytes()).hexdigest(),flush=True)
    for name in sys.argv[1:]:
        if name!='freeze':
            decode(name)
