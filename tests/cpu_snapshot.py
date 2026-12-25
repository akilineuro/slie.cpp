"""CPU public page restart, identity checks, replica isolation and fail-closed I/O."""
import hashlib
from pathlib import Path
import sys
import tempfile

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"python"))
from slie_cpp import Engine

model = sys.argv[1]
prefix = " hello"*48


def generate(worker):
    ids = [worker.submit(text+" private"*4,3) for text in (prefix," changed"+prefix,prefix)]
    generated = {key:[] for key in ids}
    for _ in range(100):
        for event in worker.tick(watch=(11,60,220,1234)):
            assert event.cached_tokens==(0 if event.id==ids[1] else 48)
            generated[event.id].append((event.token,event.logits,event.finish))
        if all(row and row[-1][2] for row in generated.values()):
            break
    else:
        raise AssertionError("failed to drain")
    s = worker.stats()
    assert s["reserved"]==s["resident"]==48 and s["hits"]==96,s
    return list(generated.values())


def deny(path,**options):
    args = dict(slots=256,public_snapshot=path,public_prefix=prefix)
    args.update(options)
    try:
        with Engine(model,**args):
            raise AssertionError("accepted invalid snapshot")
    except ValueError:
        pass


with tempfile.TemporaryDirectory() as tmp:
    root = Path(tmp)
    path = root/"public.kv"
    for text in ("","short"," hello"*15):
        deny(path,public_prefix=text)
    deny(path,slots=48)
    deny(path,kv_bytes=48*24576)
    deny(path,backend="host-check")
    deny(root)
    deny(str(path)+"\0suffix")
    assert not list(root.iterdir())
    for q8,storage in [(True,k) for k in ("fp32","bf16","int8","int4","fp8_e4m3fn")]+[(False,"fp32")]:
        opts = dict(kv_format=storage,q8=q8,concurrency=3)
        with Engine(model,slots=256,public_prefix=prefix,**opts) as control:
            assert control.snapshot_restored is None
            reference = generate(control)
        with Engine(model,slots=256,public_prefix=prefix+" ignored",public_snapshot=path,**opts) as fresh:
            assert fresh.snapshot_restored is False
            data = path.read_bytes()
            assert len(data)==72+48*fresh.stats()["bytes_per_token"]
            assert hashlib.sha256(data[:-32]).digest()==data[-32:]
            assert path.stat().st_mode&0o077==0
            assert generate(fresh)==reference
        with Engine(model,slots=512,public_prefix=prefix,public_snapshot=path,**opts) as restored:
            assert restored.snapshot_restored is True
            assert generate(restored)==reference
            restored.submit(prefix+" secret"*20,16)
            restored.tick()
            replica = restored.replica()
            assert replica.shares_model(restored)
            assert replica.shared_public_tokens(restored)==48
            assert replica.stats()["resident"]==48
            grandchild = replica.replica()
            assert grandchild.shared_public_tokens(restored)==48
        with replica:
            assert replica.snapshot_restored is None
            assert generate(replica)==reference
        with grandchild:
            assert generate(grandchild)==reference
        assert path.read_bytes()==data
        deny(path,kv_format=storage,q8=not q8)
        deny(path,kv_format=storage,q8=q8,public_prefix=" other"+prefix)
        deny(path,kv_format="fp32" if storage!="fp32" else "bf16",q8=q8)
        assert path.read_bytes()==data
        path.unlink()
        print("passed",storage,"Q8" if q8 else "float",flush=True)
    path.write_bytes(data)
    path.chmod(0o644)
    deny(path,q8=False)
    path.chmod(0o600)
    link = root/"link"
    link.symlink_to(path)
    deny(link,q8=False)
    for changed in (data[:-1],data+b"x",*(data[:i]+bytes([data[i]^1])+data[i+1:] for i in (0,8,40,len(data)-1))):
        path.write_bytes(changed)
        deny(path,q8=False)
        assert path.read_bytes()==changed
    assert set(root.iterdir())=={link,path}

# Two requests fit the scheduler width, but only one private page fits the arena.
public = " hello"*16
with Engine(model,slots=32,public_prefix=public,kv_format="bf16",concurrency=2,queue_limit=2) as base:
    with base.replica() as worker:
        assert worker.shared_public_tokens(base)==16
        pending = {worker.submit(public+suffix,3) for suffix in (" tail"," end")}
        for _ in range(20):
            for event in worker.tick():
                assert event.cached_tokens==16
                if event.finish:
                    pending.remove(event.id)
            assert 16<=worker.stats()["resident"]<=32
            if not pending:
                break
        stats = worker.stats()
        assert not pending and stats["peak_active"]==1 and stats["hits"]==32,stats
        assert stats["reserved"]==stats["resident"]==16
        assert base.stats()["hits"]==0
