"""Discard an offline shadow checkpoint mid-decode while incumbent work stays pinned."""
from adaptive_eval import root,source,models,path,read,Path,save
from slie_cpp import Engine

def trial(tag,header):
    config=dict(backend='metal',kv_format='int4',public_prefix=header,slots=3072,concurrency=8)
    prompts=read(source/'prompts.json')
    reference=read(path('original','start',tag))
    with Engine(models['start']/'start.gguf',**config) as live:
        initial=live.stats()['reserved']
        batches=[]
        for offset in [184,0]:
            jobs={live.submit(header+prompts[i],32):i for i in range(offset,offset+8)}
            tokens={i:[] for i in jobs.values()}
            def advance():
                for e in live.tick():
                    i=jobs[e.id]
                    tokens[i].append(e.token)
                    if e.finish or b'\n' in e.piece:
                        if not e.finish and not live.cancel(e.id):
                            raise RuntimeError('cancel failed')
                        del jobs[e.id]
            if offset==184:
                for _ in range(32):
                    advance()
                    if all(tokens.values()):
                        break
                assert len(jobs)==8 and all(tokens.values())
                with Engine(root/'adaptive5.gguf',**config) as shadow:
                    assert not live.shares_model(shadow) and live.shared_public_tokens(shadow)==0
                    for p in prompts[184:192]:
                        shadow.submit(header+p,32)
                    for _ in range(32):
                        if shadow.tick():
                            break
                    assert shadow.stats()['active']==8
                    advance()
                    pinned=live.stats()
                    assert pinned['active']==8
                assert live.stats()==pinned
            for _ in range(128):
                if not jobs:
                    break
                advance()
            assert not jobs
            for i,ids in tokens.items():
                assert ids==reference[i]['ids'],(tag,i)
            state=live.stats()
            assert state['reserved']==initial and not state['active'] and not state['queued']
            batches.append(dict(offset=offset,tokens=sum(map(len,tokens.values())),reserved=initial))
        return dict(active_at_discard=pinned['active'],batches=batches)

if __name__=='__main__':
    results={tag:trial(tag,h) for tag,h in [('plain',''),('catalog',Path('runs/relations-01/prefix.txt').read_text())]}
    save(root/'unload.json',results)
    print(results)
