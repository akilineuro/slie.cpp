"""Small post-fit sanity check independent of the repair and its replay bank."""
import re
from chain_data import *

questions=[
    ('arithmetic','1 + 1',2),('arithmetic','1 + 8',9),('arithmetic','1 - 8',-7),
    ('arithmetic','8 - 1',7),('arithmetic','17 + 28',45),('arithmetic','29 - 43',-14),
    ('arithmetic','12 * 13',156),('arithmetic','144 / 12',12),
    ('physics','How many meters are in one kilometer?',1000),
    ('physics','How many seconds are in one hour?',3600),
    ('physics','How many watts are in one kilowatt?',1000),
    ('physics','At a constant speed of 7 meters per second, how many meters are covered in 6 seconds?',42),
    ('physics','What is the net force in newtons on a 3 kg object accelerating at 4 meters per second squared?',12),
    ('physics','What is the speed in meters per second for a uniform motion of 80 meters in 10 seconds?',8),
    ('facts','How many planets are in our Solar System?',8),
    ('facts','How many sides does a hexagon have?',6),
    ('facts','How many bits are in an octet?',8),
    ('facts','How many protons are in a carbon atom?',6),
    ('facts','How many days are in a leap year?',366),
    ('facts','How many squares are on a standard chessboard counting only the individual cells?',64)]
def run(guard=False):
    prompts=['Answer with just the integer.\nQuestion: '+q+'\nAnswer:' for _,q,_ in questions]
    if not guard: save(root/'questions.json',questions)
    report={}
    for m,path in ([('guard',root/'guard.gguf')] if guard else [('original',Path('models/qwen.gguf')),*models.items()]):
        for tag,h in headers.items():
            rows=generate(path,h,prompts)
            save(root/f'{m}.facts.{tag}.json',rows)
            lines=[bytes.fromhex(r['raw']).decode(errors='replace').split('\n')[0].strip() for r in rows]
            good=[i for i,((_,_,answer),s) in enumerate(zip(questions,lines,strict=True))
                  if re.fullmatch(r'[+-]?[0-9]+',s) and int(s)==answer]
            report[m+'.'+tag]=dict(ids=good,lines=lines)
            print(m,tag,good,lines,flush=True)
    save(root/('guard.facts.json' if guard else 'facts.json'),report)

if __name__=='__main__':
    run()
