"""Check private prefix reuse in the trainer and its trusted controller."""
import os
from pathlib import Path
from types import SimpleNamespace
import subprocess
import sys
import tempfile

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"python"))
from slie_cpp.deployment import Deployment,Repair,_down_payload,_shared_work

trainer,model = sys.argv[1:]
os.environ["SLIE_THREADS"] = "4"


def record(first,ids,replay):
    return Repair("fixture",1e10,first,ids,True,True,True,True,replay_only=replay)


with tempfile.TemporaryDirectory() as tmp:
    folder = Path(tmp)
    # The first requested replay activation limits reuse even though inputs
    # match for one more token. Fork across one full and one partial page.
    prefix = (9707,)*20
    guard = record(20,prefix+(11,17),True)
    fit = record(21,prefix+(42,19,11),False)
    payload = _down_payload([fit],[guard],compact=True)
    assert _shared_work(payload)==(19,24)
    for data in (b"fit 2 3 4\n",b"fit 2 3 4\nkeep 2 7 8\n",
                 b"fit 2 3 4\nkeep 1 3 4\n",payload+b"span 1"+b" 1"*66+b"\n"):
        p = subprocess.run([trainer,model,folder/"invalid","--share-prefix"],
                           input=data,capture_output=True,timeout=15)
        assert p.returncode==1 and not p.stdout and not (folder/"invalid").exists()
    # Repeated tokens count once only when the trainer can actually share them.
    repeated = (b"fit 42"+b" 9707"*513+b"\n")*64
    split = repeated.replace(b"9707 9707",b"9707 9708",1)
    for data,opts in [(repeated,[]),(split,["--share-prefix"])]:
        p = subprocess.run([trainer,model,folder/"oversized",*opts],
                           input=data,capture_output=True,timeout=15)
        assert p.returncode==1 and b"position budget exceeded" in p.stderr
        assert not (folder/"oversized").exists()
    raw = subprocess.check_output([trainer,model,folder/"repeated","--share-prefix"],
                                  input=repeated,timeout=120)
    counts = dict(row.split("\t") for row in raw.decode().splitlines())
    assert counts["shared_prefix"]=="512" and counts["processed_tokens"]=="576"
    d = Deployment(SimpleNamespace(stats=dict),"fixture",mode="manual")
    a,b = d.collect(fit),d.collect(guard)
    c = d.fit_final_down(trainer,model,folder/"candidate",[a],replay_keys=[b],
        compact=True,requested=True,share_prefix=True,training_threads=4)
    assert c.path.is_file() and d.stats()["version"]=="0"*64
    values = []
    for name,opts in (("ordinary",[]),("shared",["--share-prefix"])):
        out = folder/name
        info = subprocess.check_output([trainer,model,out,*opts],input=payload,timeout=90)
        report = dict(row.split("\t") for row in info.decode().splitlines())
        assert report["protected_rows"]=="2" and report["targets"]=="2"
        assert float(report["max_drift"])<1e-4
        if opts:
            assert out.read_bytes()==c.path.read_bytes()
            assert report["processed_tokens"]=="24" and report["shared_prefix"]=="19"
        values.append(report)
    assert values[0]["recipe_id"]!=values[1]["recipe_id"]
    for k in ("initial_nll","training_nll"):
        assert abs(float(values[0][k])-float(values[1][k]))<.005
    full = subprocess.check_output([trainer,model,folder/"no-stop","--no-loss-stop"],
                                   input=payload,timeout=90)
    report = dict(row.split("\t") for row in full.decode().splitlines())
    assert report["recipe_id"]!=values[0]["recipe_id"]
    assert int(values[0]["steps"])<=int(report["steps"])<=24
    assert float(report["training_nll"])<=float(values[0]["training_nll"])
    for args in (["--no-loss-stop","--no-loss-stop"],["--fixed-norm","--no-loss-stop"],
                 ["--batch-suffixes"],["--share-prefix","--batch-suffixes","--batch-suffixes"]):
        p = subprocess.run([trainer,model,folder/"invalid",*args],input=payload,capture_output=True,timeout=15)
        assert p.returncode==1 and not p.stdout and not (folder/"invalid").exists()
    # Interleave training and replay in a single activation batch. Preserve
    # the two independent output orders for equivalent optimization.
    packed = d.fit_final_down(trainer,model,folder/"packed",[a],replay_keys=[b],
        compact=True,requested=True,share_prefix=True,batch_suffixes=True,training_threads=4)
    assert packed.digest!=c.digest and d.stats()["version"]=="0"*64
    for i,data in enumerate((payload,b"\n".join(reversed(payload.splitlines()))+b"\n")):
        out = folder/f"packed-{i}"
        raw = subprocess.check_output([trainer,model,out,"--share-prefix","--batch-suffixes"],
                                      input=data,timeout=90)
        report = dict(row.split("\t") for row in raw.decode().splitlines())
        assert report["suffix_batches"]=="1" and report["peak_forks"]=="2"
        if not i:
            assert out.read_bytes()==packed.path.read_bytes()
        for k in ("initial_nll","training_nll"):
            assert abs(float(report[k])-float(values[1][k]))<.005
    # One long history crosses a capture block. Tail rows then fill the
    # remaining space and exercise the fork count bound.
    long_row = b"keep 66"+b" 9707"*66+b" 11\n"
    guard_rows = b"".join(f"keep 2 9707 {i}\n".encode() for i in range(10,19))
    mixed = long_row+guard_rows+b"fit 42 9707 23\n"
    assert _shared_work(mixed,batch_suffixes=True)==(1,77,3,8)
    values = []
    for mode,args in (("plain",[]),("pack",["--batch-suffixes"])):
        raw = subprocess.check_output([trainer,model,folder/("mixed-"+mode),"--share-prefix",*args],
                                      input=mixed,timeout=90)
        info = dict(row.split("\t") for row in raw.decode().splitlines())
        if args:
            assert info["suffix_batches"]=="3" and info["peak_forks"]=="8"
        assert info["protected_rows"]=="11" and info["processed_tokens"]=="77"
        values.append(float(info["training_nll"]))
    assert abs(values[0]-values[1])<.005
