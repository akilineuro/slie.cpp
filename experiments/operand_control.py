"""Post-fit retention on older procedural skills without replaying these prompts."""
from operand_data import *
from roles_score import body_results,difference,counts
from chain_control import controls

def tasks():
    return [dict(t,text=t['text'].replace('tokens','shells').replace('cards','buttons')) for t in controls()]

def run():
    examples=tasks()
    texts=[prompt(t) for t in examples]
    used={s for bank,n in history().values() for s in bank}
    used.update(prompt(t) for bank in plan().values() for t in bank)
    used.update(prompt(t) for t in read(root/'rotation/practice.json'))
    assert len(set(texts))==72 and not used.intersection(texts)
    save(root/'control.json',examples)
    report={}
    for tag,h in headers.items():
        results={}
        for stage,path in {**models,'rotation':root/'rotation/operands.gguf'}.items():
            rec=generate(path,h,texts,lines=3)
            save(root/f'{stage}.blind.{tag}.json',rec)
            results[stage]=body_results(examples,rec)
        report[tag]={}
        for stage in ('after','rotation'):
            report[tag][stage]={k:difference(results['before'][k],results[stage][k]) for k in results[stage]}
            print(tag,stage,counts(report[tag][stage]['uses_variable']),flush=True)
    save(root/'blind.json',report)
if __name__=='__main__':
    run()
