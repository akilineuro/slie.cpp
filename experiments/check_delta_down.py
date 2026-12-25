"""Independently reconstruct an appended FFN adapter after attenuation."""
from hashlib import sha256
from struct import pack,unpack_from


def verify(parent,child,output,amount,info):
    p,c,actual = (path.read_bytes() for path in (parent,child,output))
    def header(blob):
        x,y,rank,alpha = unpack_from("<IIIf",blob,8)
        if (blob[:8]!=b"SLIEFFN1" or sha256(blob[:-32]).digest()!=blob[-32:]
                or len(blob)!=152+4*rank*(x+y) or alpha!=rank):
            raise ValueError("invalid final-down file")
        return x,y,rank
    x,y,k = header(p)
    u,v,r = header(c)
    if (x,y)!=(u,v) or k>=r or c[88:120]!=p[-32:] or p[24:56]!=c[24:56] or not 0<amount<1000:
        raise ValueError("lineage or strength")
    start = 120+4*x*r
    if p[120:120+4*x*k]!=c[120:120+4*x*k]:
        raise ValueError("inherited A")
    recipe = sha256(f"scale-down-delta-v1/{p[-32:].hex()}/{c[-32:].hex()}/{amount}\n".encode()).digest()
    expected = bytearray(c[:56]+recipe+c[88:start])
    for i in range(y):
        off = start+4*r*i
        old = 120+4*k*(x+i)
        if p[old:old+4*k]!=c[off:off+4*k]:
            raise ValueError("inherited B")
        expected.extend(p[old:old+4*k])
        values = unpack_from(f"<{r-k}f",c,off+4*k)
        expected.extend(pack(f"<{r-k}f",*(x*amount/1000 for x in values)))
    trailer = sha256(expected).digest()
    if actual!=expected+trailer or info!=dict(parent_id=p[-32:].hex(),source_id=c[-32:].hex(),
            recipe_id=recipe.hex(),adapter_id=trailer.hex(),strength=str(amount)):
        raise ValueError("delta round trip")
