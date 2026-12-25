"""CLI replay row limits, page-boundary capture and recipe binding."""
import hashlib
from pathlib import Path
import subprocess
import sys
import tempfile

trainer,model = sys.argv[1:]
flag = "--metal-int4-replay"
with tempfile.TemporaryDirectory() as tmp:
    path = Path(tmp)/"candidate"
    fit = b"fit 42 9707 23\n"
    for args,data in [([flag],fit),([flag,flag],fit+b"keep 2 9707 11\n"),
                      ([flag],fit+b"keep 1"+b" 1"*65+b"\n")]:
        result = subprocess.run([trainer,model,path,*args],input=data,capture_output=True)
        assert result.returncode==1 and not result.stdout and not path.exists()
    # Select positions on both sides of the Metal page boundary.
    prefix = b" 9707"*64
    payload = b"keep 64"+prefix+b" 11 17\nfit 42"+prefix+b" 23\n"
    result = subprocess.run([trainer,model,path,flag,"--share-prefix","--no-loss-stop"],
                            input=payload,capture_output=True)
    if b"Metal device unavailable" in result.stderr:
        print("Metal device unavailable")
        sys.exit(0)
    assert result.returncode==0,result.stderr
    info = dict(x.split("\t") for x in result.stdout.decode().splitlines())
    header = b"final-down-v1/log2/seed42\nno-loss-stop-v1\nshared-prefix-v1\nmetal-int4-replay-v1\n"
    digest = hashlib.sha256(header+payload).digest()
    assert info["recipe_id"]==digest.hex() and path.read_bytes()[56:88]==digest
    assert info["protected_rows"]=="6" and info["metal_int4_rows"]=="3"
    assert float(info["max_drift"])<1e-4 and info["shared_prefix"]=="63"

    tagged = "--metal-replay"
    path.unlink()
    for opts,data in [([flag,tagged],payload),([tagged,tagged],payload),([tagged],payload),
                      ([tagged],b"keep-fp16 2 9707 11\n"+fit),
                      ([tagged],b"keep-int8 1"+b" 1"*64+b"\nkeep-int4 1 1\n"+fit),
                      ([flag],b"keep-bf16 1 17\n"+fit),([],b"keep-int8 1 17\n"+fit)]:
        result = subprocess.run([trainer,model,path,*opts],input=data,capture_output=True)
        assert result.returncode==1 and not result.stdout and not path.exists()
    formats = ("int4","int8","bf16","fp32")
    mixed = b"".join(f"keep-{fmt} 2 9707 {10+i} 2\n".encode() for i,fmt in enumerate(formats))+fit
    raw = subprocess.check_output([trainer,model,path,tagged,"--share-prefix","--no-loss-stop"],input=mixed)
    info = dict(x.split("\t") for x in raw.decode().splitlines())
    assert info["protected_rows"]=="16" and all(info[f"metal_{fmt}_rows"]=="2" for fmt in formats)
    assert float(info["max_drift"])<1e-4
    digest = hashlib.sha256(header.replace(b"int4",b"tagged")+mixed).digest()
    assert path.read_bytes()[56:88]==digest and info["recipe_id"]==digest.hex()

    # Same four format tags through authorized controller collection and fit.
    sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"python"))
    from types import SimpleNamespace
    from slie_cpp.deployment import Deployment, Repair
    d = Deployment(SimpleNamespace(stats=dict),"test",mode="manual")
    def collect(ids,replay):
        return d.collect(Repair("test",1e10,2,ids,True,True,True,True,replay_only=replay))
    keys = [collect((9707,10+i,2,17),True) for i in range(4)]
    example = collect((9707,23,42),False)
    candidate = d.fit_final_down(trainer,model,Path(tmp)/"controlled",[example],
                                 replay_keys=keys,metal_replay=formats,requested=True,
                                 share_prefix=True,batch_suffixes=True,training_threads=4)
    recipe = b"final-down-v1/log2/seed42\nshared-prefix-v1\nbatch-suffixes-v1\nmetal-tagged-replay-v1\n"
    assert candidate.path.read_bytes()[56:88]==hashlib.sha256(recipe+mixed).digest()
    assert d.stats()["version"]=="0"*64 and candidate.final_down

    # Select either the first or second decision and verify the actual recipe
    # sent to the native trainer, including prefixes before the window.
    selected = b"".join((f"keep-{fmt} 2 9707 {10+i}\n" if i%2==0 else
                         f"keep-{fmt} 3 9707 {10+i} 2\n").encode()
                        for i,fmt in enumerate(formats))+fit
    short = d.fit_final_down(trainer,model,Path(tmp)/"windows",[example],
                             replay_keys=keys,metal_replay=formats,requested=True,
                             replay_windows=((1,1),(2,2))*2,
                             share_prefix=True,batch_suffixes=True,training_threads=4)
    assert short.path.read_bytes()[56:88]==hashlib.sha256(recipe+selected).digest()
    assert short.sources==candidate.sources and short.digest!=candidate.digest
    assert all(d._records[key].first==2 and len(d._records[key].ids)==4 for key in keys)
    assert d.stats()["version"]=="0"*64
