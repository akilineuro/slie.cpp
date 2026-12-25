"""CLI extended replay opt-in, failure boundaries, and numerical comparison."""
from hashlib import sha256
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

trainer,model = sys.argv[1:]
flag = "--extended-replay"
shared = "--share-prefix"
metal = "--metal-replay"
fit = b"fit 42 9707 23\n"
guard = b"keep 2 9707 11\n"

with TemporaryDirectory() as tmp:
    def attempt(name,args,body):
        path = Path(tmp)/name
        result = subprocess.run([trainer,model,path,*args],input=body,capture_output=True,timeout=90)
        if b"Metal device unavailable" in result.stderr:
            print("Metal device unavailable")
            sys.exit(0)
        return result,path

    for args,body,why in (
        ([flag],fit+guard,b"requires --share-prefix"),
        ([shared,flag,flag],fit+guard,b"option"),
        ([shared],guard*129+fit,b"too many"),
        ([shared,flag],guard*1025+fit,b"too many"),
        ([shared,flag,metal],b"keep-fp32 2 9707 11\n"*513+fit,b"1..512"),
        ([shared,flag],guard+fit*65,b"too many"),
        ([shared],b"x"*((1<<20)+1),b"1 MiB"),
        ([shared,flag],b"x"*((2<<20)+1),b"2 MiB"),
        ([shared,flag],(b"fit 42 9707"+b" 11"*600+b"\n")*32+
                       (b"fit 42 9707"+b" 17"*600+b"\n")*32,b"position budget exceeded")):
        p,out = attempt("bad",args,body)
        assert p.returncode==1 and why in p.stderr and not p.stdout and not out.exists(),p.stderr

    def train(name,args,body,header):
        p,out = attempt(name,args,body)
        assert p.returncode==0,p.stderr
        data = out.read_bytes()
        info = dict(x.split("\t") for x in p.stdout.decode().splitlines())
        assert sha256(header+body).digest()==data[56:88] and sha256(data[:-32]).digest()==data[-32:]
        assert int(info["steps"])>0 and float(info["max_drift"])<1e-4
        return data[120:-32],info

    header = b"final-down-v1/log2/seed42\nshared-prefix-v1\n"
    ordinary,base = train("base",[shared],guard+fit,header)
    extended,info = train("ext",[shared,flag],guard+fit,header+b"extended-replay-v1\n")
    assert ordinary==extended and base["training_nll"]==info["training_nll"]
    # Repeated teacher-forced prefixes intentionally make the basis rank deficient.
    body = b"".join((f"keep-{fmt} 2 9707".encode()+b" 11"*16+b"\n")*8
                    for fmt in ("fp32","int8","int4","bf16"))+fit
    _,result = train("maximum",[shared,flag,metal],body,
                     header+b"metal-tagged-replay-v1\nextended-replay-v1\n")
    assert result["protected_rows"]=="1024"
    assert all(result[f"metal_{fmt}_rows"]=="128" for fmt in ("fp32","int8","int4","bf16"))

    # A real trusted controller must independently reconstruct the recipe.
    sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"python"))
    from types import SimpleNamespace
    from slie_cpp.deployment import Deployment,Repair
    for kind,n,formats in (("cpu",129,None),("metal",65,("int4",)),
                           ("group",22,(("fp32","int8","int4"),))):
        controller = Deployment(SimpleNamespace(stats=dict),"fixture",mode="manual")
        def collect(ids,replay):
            return controller.collect(Repair("fixture",1e10,2,ids,True,True,True,True,replay_only=replay))
        key = collect((9707,23,42),False)
        replay = collect((9707,11)+(11,)*n,True)
        dest = Path(tmp)/kind
        args = dict(replay_keys=[replay],requested=True,share_prefix=True,
                    training_threads=4,metal_replay=formats)
        try:
            controller.fit_final_down(trainer,model,dest,[key],**args)
        except ValueError:
            assert not dest.exists()
        else:
            raise AssertionError("expanded replay enabled without opt-in")
        child = controller.fit_final_down(trainer,model,dest,[key],extended_replay=True,**args)
        tags = (b"keep-fp32",b"keep-int8",b"keep-int4") if kind=="group" else (
            b"keep-int4" if formats else b"keep",)
        payload = b"".join(tag+b" 2 9707"+b" 11"*n+b"\n" for tag in tags)+fit
        assert child.sources==(key,replay)
        recipe = header+(b"metal-tagged-replay-v1\n" if formats else b"")+b"extended-replay-v1\n"
        assert child.path.read_bytes()[56:88]==sha256(recipe+payload).digest()
        assert controller.stats()["version"]=="0"*64

    # Identical CPU windows may be reused even across nonadjacent Metal tags.
    # A different first position or a different last input must stay distinct.
    args_for_group = args
    reuse = "--reuse-replay"
    batch = "--batch-suffixes"
    mixed = (b"keep-int4 2 9707 11 17\nkeep-int8 3 9707 11 17\n"+
             b"keep-int8 2 9707 11 18\n"+fit+b"keep-fp32 2 9707 11 17\n")
    for args in ([reuse,shared],[reuse,metal],[reuse,metal,shared,reuse]):
        p,out = attempt("bad",args,mixed)
        assert p.returncode==1 and not out.exists()
    opts = [shared,batch,metal]
    marker = header+b"batch-suffixes-v1\nmetal-tagged-replay-v1\n"
    reference,before = train("uncached",opts,mixed,marker)
    cached,after = train("cached",opts+[reuse],mixed,marker+b"reuse-replay-v1\n")
    assert before["processed_tokens"]=="10" and after["processed_tokens"]=="8"
    assert after["reused_cpu_rows"]=="2" and after["peak_forks"]=="4"
    assert after["protected_rows"]==before["protected_rows"]=="14"
    assert reference==cached and before["training_nll"]==after["training_nll"]
    assert before["recipe_id"]!=after["recipe_id"]

    second = controller.fit_final_down(trainer,model,Path(tmp)/"reused",[key],
        extended_replay=True,reuse_replay=True,**args_for_group)
    assert second.sources==child.sources
    assert second.path.read_bytes()[120:-32]==child.path.read_bytes()[120:-32]
    assert controller.stats()["version"]=="0"*64

    # Compare like-for-like within each batching mode. Repacking can change
    # floating point rounding even on the unoptimized path.
    import struct
    packed = controller.fit_final_down(trainer,model,Path(tmp)/"packed",[key],
        extended_replay=True,batch_suffixes=True,**args_for_group)
    both = controller.fit_final_down(trainer,model,Path(tmp)/"both",[key],
        extended_replay=True,reuse_replay=True,batch_suffixes=True,**args_for_group)
    factors = packed.path.read_bytes()[120:-32]
    assert both.path.read_bytes()[120:-32]==factors
    values = struct.iter_unpack("<f",child.path.read_bytes()[120:-32])
    assert all(abs(a-b)<1e-5 for (a,),(b,) in zip(values,struct.iter_unpack("<f",factors),strict=True))
    assert controller.stats()["version"]=="0"*64
