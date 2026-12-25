"""Local two-engine shadow trial. No network, active deployment or answer routing."""
from contextlib import ExitStack
from adaptive_eval import root,source,models,path,read,Path,save
from slie_cpp import Engine

def trial(tag,header):
    prompts=read(source/'prompts.json')
    names=['start','adaptive5']
    # Whole archived batches. Include grouping, wrap, grid and bit examples.
    offsets=[0,128,152,184]
    baseline={n:read(path('original',n,tag)) for n in names}
    with ExitStack() as stack:
        engines={n:stack.enter_context(Engine(models[n]/(n+'.gguf'),backend='metal',
                       public_prefix=header,kv_format='int4',slots=3072,concurrency=8)) for n in names}
        a,b=engines.values()
        assert not a.shares_model(b) and a.shared_public_tokens(b)==0
        initial={n:e.stats() for n,e in engines.items()}
        report=dict(initial=initial,shared_tokens=a.shared_public_tokens(b),batches=[])
        for offset in offsets:
            pending={n:{e.submit(header+prompts[i],32):i for i in range(offset,offset+8)}
                     for n,e in engines.items()}
            outputs={n:{i:[] for i in queue.values()} for n,queue in pending.items()}
            peak={n:0 for n in engines}
            overlapped=False
            for _ in range(256):
                if not any(pending.values()):
                    break
                for n,e in engines.items():
                    if not pending[n]:
                        continue
                    for ev in e.tick():
                        idx=pending[n][ev.id]
                        ids=outputs[n][idx]
                        ids.append(ev.token)
                        assert len(ids)==ev.generated
                        if ev.finish or b'\n' in ev.piece:
                            if not ev.finish:
                                if not e.cancel(ev.id):
                                    raise RuntimeError('cancel failed')
                            del pending[n][ev.id]
                    stats=e.stats()
                    peak[n]=max(peak[n],stats['reserved'])
                    assert stats['reserved']<=stats['capacity']
                overlapped |= all(pending.values()) and all(any(v.values()) for v in outputs.values())
            assert overlapped and not any(pending.values())
            for n,e in engines.items():
                s=e.stats()
                assert not (s['active'] or s['queued'])
                assert s['reserved']==initial[n]['reserved']
                for i,ids in outputs[n].items():
                    assert ids==baseline[n][i]['ids'],(n,tag,i)
            report['batches'].append(dict(offset=offset,peak_reserved=peak,
                                          differing=sum(outputs['start'][i]!=v for i,v in outputs['adaptive5'].items())))
        report['final']={n:e.stats() for n,e in engines.items()}
        return report

if __name__=='__main__':
    data={tag:trial(tag,header) for tag,header in [('plain',''),('catalog',Path('runs/relations-01/prefix.txt').read_text())]}
    save(root/'isolation.json',data)
    print('Both engines matched isolated tokens across 128 responses')
