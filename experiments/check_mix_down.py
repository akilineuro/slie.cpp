"""Independent wire-format reconstruction for a pair of sibling extensions."""
from hashlib import sha256
from struct import pack,unpack_from


def verify(parent,left,right,output,share):
    def header(path):
        raw = path.read_bytes()
        x,y,k,alpha = unpack_from("<IIIf",raw,8)
        if (raw[:8]!=b"SLIEFFN1" or not 1<=k<=32 or k!=alpha or
                len(raw)!=152+4*k*(x+y) or sha256(raw[:-32]).digest()!=raw[-32:]):
            raise ValueError("invalid adapter")
        offset = 120+4*x*k
        return raw,x,y,k,raw[120:offset],[raw[j:j+4*k] for j in range(offset,len(raw)-32,4*k)]
    p,x,y,k,a,b = header(parent)
    recipe = "mix-down-v1/"+p[-32:].hex()+"/"
    rank = k
    if type(share) is not int or not 0<share<1000:
        raise ValueError("invalid share")
    for path,amount in ((left,1000-share),(right,share)):
        raw,u,v,r,fa,fb = header(path)
        if ((u,v)!=(x,y) or r<=k or raw[24:56]!=p[24:56] or raw[88:120]!=p[-32:] or
                fa[:4*x*k]!=a[:4*x*k] or any(row[:4*k]!=base[:4*k] for row,base in zip(fb,b,strict=True))):
            raise ValueError("invalid parent")
        rank += r-k
        recipe += raw[-32:].hex()+"/"
        a += fa[4*x*k:]
        for i,row in enumerate(fb):
            values = unpack_from(f"<{r-k}f",row,k*4)
            b[i] += pack(f"<{r-k}f",*(v*amount/1000 for v in values))
    tag = sha256((recipe+str(share)+"\n").encode()).digest()
    expected = p[:16]+pack("<If",rank,rank)+p[24:56]+tag+p[-32:]+a+b"".join(b)
    if rank>32 or output.read_bytes()!=expected+sha256(expected).digest():
        raise ValueError("mixed adapter mismatch")
