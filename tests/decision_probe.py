"""Sparse teacher forcing, causality and adapter identity with temporary local weights."""
import csv
import io
import math
from pathlib import Path
import subprocess
import sys
import tempfile

cli,fit,model = sys.argv[1:4]
metal = len(sys.argv)>4


def call(command,payload):
    result = subprocess.run(command,input=payload,capture_output=True,timeout=180)
    if result.returncode and b"Metal device unavailable" in result.stderr and metal:
        sys.exit(77)
    assert not result.returncode,result.stderr
    return result.stdout.decode()


def record(n,ids):
    return (" ".join(map(str,[n,*ids]))+"\n").encode()


with tempfile.TemporaryDirectory() as tmp:
    adapter = Path(tmp)/"test.slie"
    info = dict(x.split("\t") for x in call([fit,model,adapter,"--epochs","2"],
                                          record(3,[58,16,11,220,17,60])).splitlines())
    flags = ["--metal-bf16"] if metal else []
    probe = [cli,"probe-sequences",model,*flags]
    opts = ["--watch","11","--watch","60"]
    prefix = [15+i%10 for i in range(79)]
    ids = prefix+[11,220,17,60]
    # No target in the first row. A matching prompt, a second continuation
    # with a different future, divergence within page zero and a long gap.
    rows = [(79,prefix+[19]),(79,ids),(79,prefix+[11,220,18,60]),
            (79,[17]+ids[1:]),(2,[16,17,11]+[19]*132+[60]),(2,[15,16]+[11]*18)]
    payload = b"".join(record(n,row) for n,row in rows)
    table = list(csv.DictReader(io.StringIO(call([*probe,*opts,adapter],payload)),delimiter="\t"))
    keys = [(i,k,tag) for i,(start,row) in enumerate(rows) for k in range(start,len(row))
            if row[k] in (11,60) for tag in ("base",info["adapter_id"])]
    assert [(int(t["row"]),int(t["position"]),t["adapter"]) for t in table]==keys
    for t,(i,k,tag) in zip(table,keys,strict=True):
        assert int(t["target"])==rows[i][1][k] and math.isfinite(float(t["nll"]))
        assert max(float(t[f"score_{x}"]) for x in (11,60))<=float(t["top_score"])
    for j in range(2):
        assert table[j]["predicted"]==table[4+j]["predicted"]
        assert table[j]["nll"]==table[4+j]["nll"]
    # A changed prefix scored alone must not depend on a previous session.
    independent = call([*probe,*opts,adapter],record(79,rows[3][1]))
    independent = list(csv.DictReader(io.StringIO(independent),delimiter="\t"))
    assert independent==[dict(t,row="0") for t in table[8:12]]
    if not metal:
        dense = call([cli,"explain-sequences",model,*opts,adapter],record(79,ids))
        expected = [t for t in csv.DictReader(io.StringIO(dense),delimiter="\t") if int(t["target"]) in (11,60)]
        for actual,ref in zip(table[:4],expected,strict=True):
            for key in ("position","adapter","target","predicted","nll","score_11","score_60"):
                assert actual[key]==ref[key],(key,actual,ref)
        for extra,data in [([],payload),(opts*2,payload),(["--float-body"],payload),
                           (["--watch","151936"],payload),(opts,b"0 1 2\n"),(opts,b"1 1 11\n2 1 2\n")]:
            result = subprocess.run([*probe,*extra,adapter],input=data,capture_output=True)
            assert result.returncode==1 and not result.stdout
    if metal:
        path=Path(tmp)/"capture.slie"
        capture="--metal-bf16-capture"
        options=["--sequence-margin","--dual-precision","--recompute-logits","--protect-last","1"]
        # Supervision crosses the page boundary, followed by one private replay.
        repairs=record(63,prefix[:63]+[11,60,11])
        replay=record(4,[17,18,19,20,60,11])
        large=record(1,[19]*257)+replay
        for args,data,message in [
                (options,large,b"Metal training capture exceeds"),
                (options[1:],repairs+replay,b"recomputation requires sequence margin"),
                (options[:1]+options[2:],repairs+replay,b"Metal capture requires"),
                (options[:2]+options[3:],repairs+replay,b"Metal capture requires"),
                (options+[capture],repairs+replay,b"invalid fit option")]:
            result=subprocess.run([fit,model,path,*args,capture],input=data,capture_output=True)
            assert result.returncode==1 and message in result.stderr and not path.exists(),result.stderr
        stats=dict(line.split("\t") for line in call([fit,model,path,*options,capture],repairs+replay).splitlines())
        assert stats["metal_bf16_capture"]==stats["dual_precision"]=="1"
        assert stats["protected_targets"]==stats["guarded_targets"]=="6"
        assert stats["targets"]=="9" and float(stats["max_protected_logit_drift"])==0
        assert float(stats["training_nll"])<float(stats["initial_nll"])
        for device in ([],flags):
            raw=call([cli,"probe-sequences",model,*device,*opts,path],repairs+replay)
            paired=list(csv.DictReader(io.StringIO(raw),delimiter="\t"))
            assert len(paired)==10
            for before,after in zip(paired[::2],paired[1::2],strict=True):
                assert after["adapter"]==stats["adapter_id"]
                if before["row"]=="0":
                    assert after["predicted"]==before["target"]
                else:
                    assert before==dict(after,adapter="base")
