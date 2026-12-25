"""Exercise the native sibling mixer with asymmetric, independently built deltas."""
from hashlib import sha256
from pathlib import Path
from struct import pack, unpack_from
import subprocess
import sys
import tempfile

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from experiments.check_mix_down import verify

trainer,tool,model = sys.argv[1:]


def write(path,body):
    path.write_bytes(body+sha256(body).digest())
    return path


def child(name,extra,sign):
    rank = k+extra
    header = raw[:16]+pack("<If",rank,rank)+raw[24:56]+sha256(name.encode()).digest()+raw[-32:]
    start = 120+x*k*4
    a = raw[120:start]+b"".join(pack("<f",sign*((j%17)-8)/127) for j in range(x*extra))
    b = bytearray()
    for i in range(y):
        b.extend(raw[start+i*k*4:start+(i+1)*k*4])
        for j in range(extra):
            b.extend(pack("<f",sign*((i+j)%19-9)/131))
    return write(root/name,header+a+b)


def reject(p,a,b,out,amount):
    before = out.read_bytes() if out.exists() else None
    c = subprocess.run([tool,model,p,a,b,out,str(amount)],capture_output=True,timeout=45)
    if c.returncode!=1 or c.stdout or not c.stderr or (out.read_bytes() if out.exists() else None)!=before:
        raise AssertionError((amount,c.stderr))


with tempfile.TemporaryDirectory() as tmp:
    root = Path(tmp)
    parent = root/"parent"
    subprocess.run([trainer,model,parent],input=b"span 2 9707 11 17\n",check=True,timeout=90,stdout=subprocess.PIPE)
    raw = parent.read_bytes()
    x,y,k = unpack_from("<III",raw,8)
    left,right = child("left",1,1),child("right",3,-1)
    originals = {p:p.read_bytes() for p in (parent,left,right)}
    for share in (1,333,999):
        dest = root/str(share)
        output = subprocess.check_output([tool,model,parent,left,right,dest,str(share)],timeout=45,text=True)
        info = dict(row.split("\t") for row in output.splitlines())
        verify(parent,left,right,dest,share)
        if info!=dict(adapter_id=dest.read_bytes()[-32:].hex(),rank=str(k+4)):
            raise AssertionError("metadata mismatch")
    bad = root/"bad"
    for value in ("",0,1000,-3,"0.5","333x","4294967296"):
        reject(parent,left,right,bad,value)
    reject(parent,left,right,dest,500)
    reject(parent,left,right,left,500)
    reject(parent,left,left,bad,500)
    reject(parent,parent,right,bad,500)
    reject(parent,left,child("huge",32-k,1),bad,500)
    for offset in (88,120,120+(k+1)*(x+y-1)*4):
        edited = bytearray(originals[left][:-32])
        edited[offset] ^= 1
        reject(parent,write(root/"forged",edited),right,bad,500)
    if any(p.read_bytes()!=data for p,data in originals.items()):
        raise AssertionError("input modified")
