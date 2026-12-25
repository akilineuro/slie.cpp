"""Validate stage timings, deterministic fingerprints and profile dimensions."""
import csv
import math
import re
import subprocess
import sys

binary,model=sys.argv[1:]
for args in (("0","1","1"),("65","1","1"),("8","0","1"),("8","9","1"),
             ("8","1","0"),("8","1","1001"),("8x","1","1")):
    result=subprocess.run([binary,model,*args],capture_output=True,text=True)
    assert result.returncode==1 and "invalid count" in result.stderr and not result.stdout
output=subprocess.check_output([binary,model,"9","3","2"],text=True)
rows=list(csv.DictReader(output.splitlines()))
assert [row["run"] for row in rows]==["1","2"]
for row in rows:
    assert row["positions"]=="9" and row["rows"]=="3"
    for key in ("features_ms","head_ms"):
        assert 0<float(row[key])<math.inf
    for key in ("features_sha256","scores_sha256"):
        assert re.fullmatch("[0-9a-f]{64}",row[key]) and row[key]==rows[0][key]

# Details must account for a subset of the full feature time and exclude
# prefix warmup. Replaying the suffix must match an uninterrupted batch.
def profile(n,prefix,*format_args):
    raw=subprocess.check_output([binary,model,str(n),"3","2",str(prefix),*format_args],text=True)
    result=list(csv.DictReader(raw.splitlines()))
    assert len(result)==2
    for row in result:
        assert int(row["prefix"])==prefix
        if format_args:
            assert row["kv_format"]==format_args[0]
        else:
            assert "kv_format" not in row
        parts=[float(row[k]) for k in ("qkv_ms","attention_ms","projection_ms","ffn_ms")]
        ffn=[float(row[k]) for k in ("ffn_norm_ms","gate_ms","up_ms","activation_ms","down_ms")]
        assert min(ffn)>0 and math.isclose(sum(ffn),float(row["ffn_ms"]),rel_tol=2e-5)
        assert min(parts)>0 and sum(parts)<=float(row["features_ms"])*1.0001
        for key in ("features_sha256","scores_sha256"):
            assert row[key]==result[0][key]
    return result[0]

full=profile(25,0)
suffix=profile(9,16)
zero=profile(9,0)
for key in ("features_sha256","scores_sha256"):
    assert full[key]==suffix[key] and zero[key]==rows[0][key]
for prefix in ("1","-16","16x","32768"):
    result=subprocess.run([binary,model,"9","3","1",prefix],capture_output=True,text=True)
    assert result.returncode==1 and not result.stdout

explicit=profile(9,16,"bf16")
full32=profile(25,0,"fp32")
suffix32=profile(9,16,"fp32")
for key in ("features_sha256","scores_sha256"):
    assert explicit[key]==suffix[key]
    assert full32[key]==suffix32[key]
    assert suffix32[key]!=explicit[key]
bad=subprocess.run([binary,model,"9","3","1","16","unknown"],capture_output=True,text=True)
assert bad.returncode==1 and "expected bf16 or fp32" in bad.stderr and not bad.stdout
