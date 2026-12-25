"""Exercise the trusted operator's opt-in path with local synthetic examples."""
from pathlib import Path
import subprocess
import sys
import tempfile
import time

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from experiments import range_count as prompts
from slie_cpp import Engine
from slie_cpp.deployment import BASE,Deployment,Repair

cli,fit,model=sys.argv[1:]
scope="metal-count-fixture"


def ids(text):
    return tuple(map(int,subprocess.check_output([cli,"tokenize",model,text,"--special"]).split()))


def sample(n):
    prompt=ids(prompts.question((288,n),"bare"))
    value=len(range(288,288+n))
    answer=ids(str(value)+"<|im_end|>")
    return Repair(scope,time.time()+300,len(prompt),prompt+answer,True,True,True,True,replay_only=n==1)


def generate(engine,version,n):
    job=engine._submit(version,prompts.question((288,n),"bare"),12,special=True)
    answer=b""
    for _ in range(32):
        for event in engine.tick():
            assert event.id==job
            answer+=event.piece
            if event.finish:
                assert event.finish=="stop"
                return answer
    raise AssertionError("incomplete generation")


with tempfile.TemporaryDirectory() as tmp, Engine(model,backend="metal",kv_format="bf16",slots=512,
                                                concurrency=2) as e:
    d=Deployment(e,scope,mode="manual")
    repair=d.collect(sample(8))
    guard=d.collect(sample(1))
    path=Path(tmp)/"fixture.slie"
    def train(**options):
        return d.fit_sequence(fit,model,path,[repair],replay_keys=[guard],**options)
    for kw,error in ((dict(metal_capture=True),PermissionError),
                     (dict(metal_capture=1,requested=True),ValueError)):
        try:
            train(**kw)
        except error:
            pass
        else:
            raise AssertionError("invalid request accepted")
        assert not path.exists()
    original=generate(e,0,8)
    assert original!=b"8" and generate(e,0,1)==b"1"
    candidate=train(metal_capture=True,requested=True)
    assert candidate.sources==(repair,guard) and candidate.parent==BASE
    assert d.stats()["version"]==BASE and not d.stats()["canary"]
    assert generate(e,0,8)==original
    with Engine(model,backend="metal",kv_format="bf16",slots=512,concurrency=2) as sandbox:
        version=sandbox._stage(path,candidate.digest,BASE)
        assert generate(sandbox,version,8)==b"8" and generate(sandbox,version,1)==b"1"
        assert sandbox._retire(version)
    d.forget(guard)
    assert candidate.digest not in d._issued and not d._training
