"""Independent fixtures with known spectra, dependent rows and forged ancestry."""
from hashlib import sha256
from pathlib import Path
from struct import pack, unpack_from
import subprocess
import sys
import tempfile

trainer,tool,model = sys.argv[1:]


def write(name,body):
    path = folder/name
    path.write_bytes(body+sha256(body).digest())
    return path


def extend(name,parent,rows):
    raw = parent.read_bytes()
    x,y,k = unpack_from("<III",raw,8)
    rank = k+len(rows)
    head = raw[:16]+pack("<If",rank,rank)+raw[24:56]+sha256(name.encode()).digest()+raw[-32:]
    offset = 120+4*k*x
    a = raw[120:offset]+b"".join(pack("<ff",*u)+bytes(4*(x-2)) for u,v in rows)
    b = bytearray()
    for i in range(y):
        b.extend(raw[offset+4*k*i:offset+4*k*(i+1)])
        for u,v in rows:
            b.extend(pack("<f",v[i] if i<2 else 0.0))
    return write(name,head+a+b)


def reject(out,n,*paths):
    before = out.read_bytes() if out.exists() else None
    p = subprocess.run([tool,model,out,str(n),base,*paths],capture_output=True,timeout=45)
    if p.returncode!=1 or not p.stderr or p.stdout or (out.read_bytes() if out.exists() else None)!=before:
        raise AssertionError((n,p.stderr))


def trial(name,chain,expected):
    out = folder/name
    n = k+1
    args = [tool,model,out,str(n),base,*chain]
    subprocess.run(args,check=True,capture_output=True,timeout=45)
    raw = out.read_bytes()
    if raw[88:120]!=original[-32:] or raw[-32:]!=sha256(raw[:-32]).digest() or len(raw)!=152+4*n*(x+y):
        raise AssertionError("lineage or extent")
    if raw[120:120+4*k*x]!=original[120:120+4*k*x]:
        raise AssertionError("parent A")
    a = unpack_from(f"<{x}f",raw,120+4*k*x)
    if any(a[2:]):
        raise AssertionError("unexpected A support")
    for i in range(y):
        old = 120+4*k*(x+i)
        at = 120+4*n*(x+i)
        if raw[at:at+4*k]!=original[old:old+4*k]:
            raise AssertionError("parent B")
        v, = unpack_from("<f",raw,at+4*k)
        for j in range(2):
            target = expected[i][j] if i<2 else 0
            if not abs(v*a[j]-target)<2e-6:
                raise AssertionError((i,j,target,v*a[j]))
    return out


with tempfile.TemporaryDirectory() as tmp:
    folder = Path(tmp)
    base = folder/"base"
    subprocess.run([trainer,model,base],input=b"span 2 9707 11 17\n",check=True,timeout=90,stdout=subprocess.PIPE)
    original = base.read_bytes()
    x,y,k = unpack_from("<III",original,8)
    # Symmetric [[3,1],[1,3]] has leading singular component [[2,2],[2,2]].
    middle = extend("middle",base,[((1,0),(3,1))])
    tip = extend("tip",middle,[((0,1),(1,3))])
    compact = trial("out",[middle,tip],[[2,2],[2,2]])
    dependent = extend("dependent",base,[((1,2),(1,2)),((-2,-4),(3,1)),((0,0),(1,1))])
    trial("dependent-out",[dependent],[[-5,-10],[0,0]])
    empty = extend("zero",base,[((1,2),(0,0)),((0,0),(1,1))])
    trial("zero-out",[empty],[[0,0],[0,0]])
    bad = folder/"bad"
    for rank in ("","-1","1.2","32","8x",k,k+2):
        reject(bad,rank,middle,tip)
    reject(bad,k+1,tip)
    reject(bad,k+1,middle,dependent)
    reject(compact,k+1,middle,tip)
    reject(base,k+1,middle,tip)
    for offset in (120,120+4*(k+2)*(x+y-1)):
        body = bytearray(tip.read_bytes()[:-32])
        body[offset] ^= 1
        reject(bad,k+1,middle,write("forged",body))
    if original!=base.read_bytes():
        raise AssertionError("parent overwritten")
