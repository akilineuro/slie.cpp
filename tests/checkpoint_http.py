"""Synthetic loopback service transition with immutable test identities only."""
import asyncio
from threading import Event
from unittest.mock import patch
import json
from pathlib import Path
from aiohttp.test_utils import TestClient, TestServer
from slie_cpp import Engine
from slie_cpp.checkpoints import CheckpointPair
from slie_cpp.server import create_app, DISPATCH

base=Path('models/qwen.gguf')
fixture=Path('runs/granular-01/start.gguf')
old='1d9614638d18024d0fbb36575a15f1302a3adf044df10345688ec4f6e1c4ff32'
new='3f6ff205ba6d09f93e9e0549dbc14f5eaf24b317cef2bb7e5c21ba64bf54f3b3'
prompts=json.loads(Path('runs/granular-01/prompts.json').read_text())

class TestPair(CheckpointPair):
    # Force the transition within a real stream regardless of machine speed.
    hook=None
    def tick(self):
        events=super().tick()
        if self.hook and any(e.generated==1 and not e.finish for e in events):
            fn,self.hook=self.hook,None
            fn()
        return events

def drain(engine):
    out={}
    for _ in range(256):
        for e in engine.tick():
            out.setdefault(e.id,bytearray()).extend(e.piece)
        if not engine.stats()['active'] and not engine.stats()['queued']:
            return {k:v.decode(errors='replace') for k,v in out.items()}
    raise AssertionError('stalled')

def reference(path,config,header):
    with Engine(path,**config) as e:
        texts={}
        for i in (4,14,131,133,0,31):
            key=e.submit(header+prompts[i],16)
            texts[i]=drain(e)[key]
        return texts

async def run(header):
    config=dict(slots=3072,concurrency=1,queue_limit=8,kv_format='int4',
                public_prefix=header,backend='metal')
    a,b=[reference(path,config,header) for path in (base,fixture)]
    i=next(i for i in a if a[i]!=b[i])
    with TestPair(base,**config) as pair:
        assert pair.active_digest==old
        pair.stage(fixture,expected=new)
        def activate():
            pair.activate(parent=old,candidate=new,review=lambda p,c:(p,c)==(old,new))
        def rollback():
            pair.rollback(candidate=new)
        prompt=header+prompts[i]
        # Pin native queued jobs as well as active jobs. Native IDs repeat
        # across separate engines. Cancel one while leaving the others intact.
        x,y,z=[pair.submit(prompt,16) for _ in range(3)]
        activate()
        w=pair.submit(prompt,16)
        assert pair.cancel(z) and not pair.cancel(z)
        rollback()
        try:
            pair.retire(digest=new)
        except RuntimeError:
            pass
        else:
            raise AssertionError('retired busy checkpoint')
        assert drain(pair)=={x:a[i],y:a[i],w:b[i]}
        pair.retire(digest=new)
        pair.stage(fixture,expected=new)
        async with TestClient(TestServer(create_app(pair))) as client:
            data=dict(model='qwen',prompt=prompt,stream=True,max_tokens=16)
            for key in ('checkpoint','activate','rollback','review'):
                async with client.post('/v1/completions',json={**data,key:new}) as resp:
                    assert resp.status==400
            for fn,expected in ((activate,a[i]),(rollback,b[i]),(None,a[i])):
                pair.hook=fn
                async with client.post('/v1/completions',json=data) as resp:
                    assert resp.status==200
                    chunks=[]
                    async for line in resp.content:
                        if line==b'data: [DONE]\n':
                            break
                        if line.startswith(b'data: '):
                            chunks.append(json.loads(line[6:])['choices'][0]['text'])
                    else:
                        raise AssertionError('incomplete stream')
                    assert pair.hook is None and ''.join(chunks)==expected
        pair.retire(digest=new)
        stats=pair.stats()
        assert stats['pinned_requests']==0 and stats['checkpoint_rollbacks']==2
        assert stats['reserved']==(2048 if header else 0)
        pair.stage(fixture,expected=new)
        entered,resume=Event(),Event()
        def block():
            activate()
            entered.set()
            if not resume.wait(10):
                raise AssertionError('fault barrier timeout')
        pair.hook=block
        app=create_app(pair)
        async with TestClient(TestServer(app)) as client:
            incumbent=asyncio.ensure_future(client.post('/v1/completions',json=data))
            try:
                assert await asyncio.to_thread(entered.wait,10)
                failed=asyncio.ensure_future(client.post('/v1/completions',json={**data,'stream':False}))
                async with asyncio.timeout(5):
                    while not app[DISPATCH].pending:
                        await asyncio.sleep(.001)
                with patch.object(pair._live.engine,'tick',side_effect=RuntimeError('fixture failure')):
                    resume.set()
                    async with await failed as r:
                        assert r.status==503
            finally:
                resume.set()
            async with await incumbent as r:
                assert r.status==200
                lines=(await r.read()).splitlines()
                assert b'data: [DONE]' in lines
                content=''.join(json.loads(t[6:])['choices'][0]['text'] for t in lines
                                if t.startswith(b'data: {'))
                assert content==a[i]
            assert pair.active_digest==old
            async with client.post('/v1/completions',json={**data,'stream':False}) as r:
                assert r.status==200 and (await r.json())['choices'][0]['text']==a[i]
        pair.retire(digest=new)
        stats=pair.stats()
        assert stats['checkpoint_rollbacks']==3 and not stats['pinned_requests']
        assert stats['reserved']==(2048 if header else 0)
        print('catalog' if header else 'plain',i,stats,flush=True)

if __name__=='__main__':
    for h in ('',Path('runs/relations-01/prefix.txt').read_text()):
        asyncio.run(run(h))
