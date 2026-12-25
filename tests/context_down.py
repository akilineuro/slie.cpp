"""Metal context gate integration test. Requires a local Qwen context policy."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"experiments"))
from slie_cpp.context_update import context_update
import json
from context_eval import Engine,MODEL,SOURCE,TERM,PREFIX,stage,generate


def reject(e,root,limits):
    try:
        stage(e,root,limits)
    except ValueError:
        return
    raise AssertionError('invalid stage accepted')


def run(root):
    rank=len(json.loads((root/'gate.json').read_text())['minimum'])
    with Engine(MODEL,backend='cpu',slots=128,concurrency=1) as cpu:
        reject(cpu,root,'context')
    for prefix in ('',PREFIX):
        with Engine(MODEL,backend='metal',slots=3072,concurrency=8,public_prefix=prefix,kv_format='int4') as e:
            for bad in ([],[1],[1,2,3],[float('nan')]*rank,[float('inf')]*rank):
                reject(e,root,bad)
            prompts=[SOURCE[-1],TERM[-1]]*4
            update=stage(e,root,'always')
            baseline=generate(e,prefix,prompts,[0]*8)
            live=generate(e,prefix,prompts,[update]*8)
            if live==baseline:
                raise AssertionError('no effect')
            assert e._retire(update)
            on=stage(e,root,[-1e9]*rank)
            off=stage(e,root,[1e9]*rank)
            slots=[on,off,off,on,0,0,on,off]
            mixed=generate(e,prefix,prompts,slots)
            assert mixed==[live[i] if v==on else baseline[i] for i,v in enumerate(slots)]
            assert e._retire(on) and e._retire(off)
            gate=stage(e,root)
            gated=generate(e,prefix,prompts,[gate]*8)
            slots=[gate,0,0,gate,0,gate,gate,0]
            assert generate(e,prefix,prompts,slots)==[gated[i] if v else baseline[i] for i,v in enumerate(slots)]
            assert e._retire(gate)
            assert generate(e,prefix,prompts,[0]*8)==baseline
            with context_update(e,root) as submit:
                key=submit(prefix+SOURCE[-1],1)
                original=e.submit(prefix+SOURCE[-1],1)
            try:
                submit(prefix+SOURCE[-1],1)
            except ValueError:
                pass
            else:
                raise AssertionError('retired policy accepted another request')
            observed={}
            for _ in range(16):
                for event in e.tick():
                    observed[event.id]=event.token
                if len(observed)==2:
                    break
            assert observed=={key:gated[0]['ids'][0],original:baseline[0]['ids'][0]}
            print('shared tokens',2048 if prefix else 0,'pass',flush=True)


if __name__=='__main__':
    run(Path(sys.argv[1]))
