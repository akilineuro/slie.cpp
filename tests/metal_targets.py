"""Verify selected Metal target spans against inference loss and host authorization."""
from hashlib import sha256
from pathlib import Path
import csv
import subprocess
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"python"))
from slie_cpp.deployment import Deployment,Repair

cli,trainer,model = sys.argv[1:]
flag = "--metal-targets"
with TemporaryDirectory() as directory:
    folder = Path(directory)
    prefix = (9707,)*65
    def line(*fields):
        return (" ".join(map(str,fields))+"\n").encode()
    guard = line("keep",66,*prefix,11)
    target = line("span-at",65,66,*prefix,23,42,19)
    bad = folder/"bad"
    for args,body in ((["--pace-metal"],guard),(["--pace-metal","--pace-metal",flag,"int4"],target),
                      (["--phase-times","--phase-times",flag,"int4"],target),
                      ([flag,"bad"],target),([flag,"fp32",flag,"fp32"],target),
                      ([flag,"int4"],b"span 2 9707 11 42\n"),([flag,"int8"],b"fit 42 9707 11\n"),
                      ([],target),([flag,"int8"],b"span-at 0 1 1 2\n"),
                      ([flag,"int8"],b"span-at 2 1 1 2\n"),([flag,"int4"],target*33),
                      ([flag,"int4","--share-prefix"],guard+b"span-at 1 2 9707 11 42\n")):
        p = subprocess.run([trainer,model,bad,*args],input=body,capture_output=True,timeout=30)
        assert p.returncode==1 and not p.stdout and not bad.exists(),p

    for fmt in ("fp32","int4","bf16","int8"):
        result = folder/fmt
        p = subprocess.run([trainer,model,result,flag,fmt,"--share-prefix","--batch-suffixes"],
                           input=guard+target,capture_output=True,timeout=90)
        if b"Metal device unavailable" in p.stderr:
            sys.exit(77)
        assert not p.returncode,p.stderr
        info = dict(x.split("\t") for x in p.stdout.decode().splitlines())
        header = ("final-down-v1/log2/seed42\nshared-prefix-v1\nbatch-suffixes-v1\n"
                  f"metal-targets-v1/{fmt}\n").encode()
        assert info["recipe_id"]==sha256(header+guard+target).hexdigest()
        assert info["targets"]=="2" and info["protected_rows"]=="1" and info["target_kv"]==fmt
        assert info["processed_tokens"]=="66" and info["shared_prefix"]=="64"
        data = line(65,*prefix,23,42,0)+line(65,*prefix,23,42,19,0)
        scores = subprocess.check_output([cli,"margins-down",model,"metal",fmt,"64",result],
                                         input=data,timeout=90)
        table = list(csv.DictReader(scores.decode().splitlines(),delimiter="\t"))
        for name,field in (("base","initial_nll"),(info["adapter_id"],"training_nll")):
            values = [float(t["nll"]) for t in table if t["adapter"]==name]
            assert len(values)==2 and abs(sum(values)/2-float(info[field]))<.001
        assert not any(k.startswith("phase_") for k in info)
        if fmt=="int4":
            timed = folder/"timed"
            raw = subprocess.check_output([trainer,model,timed,"--phase-times","--pace-metal",flag,fmt,
                                           "--share-prefix","--batch-suffixes"],input=guard+target,timeout=90)
            measured = dict(x.split("\t") for x in raw.decode().splitlines())
            stamps = [int(measured.pop(f"phase_{name}_ns")) for name in
                      ("setup","cpu_capture","metal_setup","metal_targets","optimization","save_verify","end")]
            assert stamps==sorted(stamps) and stamps[0]<stamps[-1]
            assert measured==info and timed.read_bytes()==result.read_bytes()
            d = Deployment(SimpleNamespace(stats=dict),"fixture",mode="manual")
            def collect(suffix,replay):
                return d.collect(Repair("fixture",1e10,65,prefix+suffix,True,True,True,True,replay_only=replay))
            a,b = collect((23,42,19,17),False),collect((11,17),True)
            path = folder/"manual"
            args = dict(replay_keys=[b],target_windows=((2,3),),replay_windows=((2,2),),
                        metal_targets=fmt,share_prefix=True,batch_suffixes=True,training_threads=4)
            try:
                d.fit_final_down(trainer,model,path,[a],**args)
            except PermissionError:
                assert not path.exists()
            else:
                raise AssertionError("missing training approval")
            candidate = d.fit_final_down(trainer,model,path,[a],requested=True,**args)
            assert candidate.sources==(a,b) and path.read_bytes()==result.read_bytes()
            assert d.stats()["version"]=="0"*64
            tagged = d.fit_final_down(trainer,model,folder/"tagged",[a],requested=True,
                metal_replay=(("int4","int8"),),pace_metal=True,reuse_replay=True,**args)
            recipe = (b"final-down-v1/log2/seed42\nshared-prefix-v1\nbatch-suffixes-v1\n"
                      b"metal-tagged-replay-v1\nreuse-replay-v1\nmetal-targets-v1/int4\n")
            payload = line("keep-at-int4",65,66,*prefix,11)+line("keep-at-int8",65,66,*prefix,11)+target
            assert tagged.path.read_bytes()[56:88]==sha256(recipe+payload).digest()
            assert tagged.sources==(a,b) and d.stats()["version"]=="0"*64
