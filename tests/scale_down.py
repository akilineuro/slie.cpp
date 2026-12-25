"""Verify every FP32 coefficient and reject invalid or destructive scaling requests."""
from pathlib import Path
import hashlib
import subprocess
import sys
import tempfile

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from experiments.slice_strength import verify_scaled

trainer,scale,model=sys.argv[1:]


def reject(source,out,strength):
    p=subprocess.run([scale,model,source,out,strength],capture_output=True,timeout=30)
    if p.returncode!=1 or p.stdout or not p.stderr:
        raise AssertionError("bad candidate was not rejected")


with tempfile.TemporaryDirectory() as folder:
    root=Path(folder)
    source=root/"source"
    subprocess.run([trainer,model,source],input=b"span 2 9707 11 17\n",
                   check=True,timeout=90,stdout=subprocess.PIPE)
    before=source.read_bytes()
    for strength in ("","0","1000","1.0","-1","nan","42x","4294967296"):
        reject(source,root/"bad",strength)
    for amount in (1,333,500,999):
        out=root/str(amount)
        data=subprocess.check_output([scale,model,source,out,str(amount)],text=True,timeout=30)
        info=dict(row.split("\t") for row in data.splitlines())
        verify_scaled(source,out,amount,info)
    saved=out.read_bytes()
    reject(source,out,"100")
    if out.read_bytes()!=saved:
        raise AssertionError("overwritten output")
    reject(source,source,"500")
    forged=root/"child"
    data=before[:88]+before[-32:]+before[120:-32]
    forged.write_bytes(data+hashlib.sha256(data).digest())
    reject(forged,root/"bad","500")
    forged.write_bytes(before[:-1])
    reject(forged,root/"bad","500")
    if (root/"bad").exists() or source.read_bytes()!=before:
        raise AssertionError("unexpected output or source change")

    from experiments.check_delta_down import verify
    from struct import unpack_from
    child = root/"appended"
    subprocess.run([trainer,model,child,"--parent",source],input=b"span 2 9707 11 18\n",
                   check=True,timeout=90,stdout=subprocess.PIPE)
    original = child.read_bytes()
    reject(child,root/"missing-parent","500")
    for amount in (1,333,500,999):
        output = root/f"appended-{amount}"
        report = subprocess.check_output([scale,model,child,output,str(amount),"--parent",source],
                                         text=True,timeout=30)
        verify(source,child,output,amount,dict(line.split("\t") for line in report.splitlines()))
    def invalid(candidate,parent,output):
        result = subprocess.run([scale,model,candidate,output,"500","--parent",parent],
                                capture_output=True,timeout=30)
        if result.returncode!=1 or result.stdout or not result.stderr:
            raise AssertionError("invalid lineage or destination accepted")
    invalid(child,out,root/"bad")
    invalid(child,source,child)
    invalid(child,source,source)
    invalid(source,source,root/"bad")
    x,y,rank = unpack_from("<III",original,8)
    for offset in (120,120+4*rank*(x+y-1)):
        modified = bytearray(original[:-32])
        modified[offset] ^= 1
        forged.write_bytes(modified+hashlib.sha256(modified).digest())
        invalid(forged,source,root/"bad")
    if (root/"bad").exists() or child.read_bytes()!=original or source.read_bytes()!=before:
        raise AssertionError("unexpected output or source change")

    # Reusing one model must not accumulate rounding or mutate an earlier output.
    for name,adapter,args,prefix in (("base-grid",source,[],""),
                                     ("child-grid",child,["--parent",source],"appended-")):
        folder = root/name
        for text in ("",",1","1,","1,,2","1,1","3,2","1,1000","2,2x"):
            bad = subprocess.run([scale,model,adapter,folder,"--grid",text,*args],
                                 capture_output=True,timeout=30)
            if bad.returncode!=1 or bad.stdout or not bad.stderr or folder.exists():
                raise AssertionError("invalid strength list created output")
        args = [scale,model,adapter,folder,"--grid","1,333,500,999",*args]
        report = subprocess.check_output(args,text=True,timeout=30)
        if [s for s in report.splitlines() if s.startswith("strength\t")]!=[
                f"strength\t{k}" for k in (1,333,500,999)]:
            raise AssertionError("grid output order")
        duplicate = subprocess.run(args,capture_output=True,timeout=30)
        if duplicate.returncode!=1 or duplicate.stdout or not duplicate.stderr:
            raise AssertionError("existing grid reused")
        for k in (1,333,500,999):
            if (folder/f"{k}.slie").read_bytes()!=(root/f"{prefix}{k}").read_bytes():
                raise AssertionError("grid and standalone outputs differ")
