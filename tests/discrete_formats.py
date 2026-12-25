"""Exercise the same forward pass with synthetic GGUF files on host, CUDA or HIP."""
from gguf_fixture import string
import hashlib
import math
from pathlib import Path
import random
from struct import pack
import subprocess
import sys
import tempfile


def fixture(kind,tied):
    rng = random.Random(100+kind)
    def data(n,k):
        if k in (0,1,30):
            values = [rng.randint(-32,32)/1024 for _ in range(n)]
            if k==30:
                return b"".join(pack("<f",x)[2:] for x in values)
            return pack("<"+str(n)+("f" if k==0 else "e"),*values)
        if k==12:
            return b"".join(pack("<ee",2**-14,2**-12)+rng.randbytes(140) for _ in range(n//256))
        if k==14:
            return b"".join(rng.randbytes(208)+pack("<e",2**-17) for _ in range(n//256))
        size,scale = {2:(16,.001),6:(20,2**-9),8:(32,2**-12)}[k]
        return b"".join(pack("<e",scale)+rng.randbytes(size) for _ in range(n//32))

    fields = {
        "general.architecture":pack("<I",8)+string("qwen2"),
        "tokenizer.ggml.tokens":pack("<IIQ",9,8,17)+b"".join(map(string,"abcdefghijklmnopq")),
        "qwen2.attention.layer_norm_rms_epsilon":pack("<If",6,1e-6)}
    for name,v in {"block_count":1,"context_length":32,"embedding_length":256,
                   "feed_forward_length":256,"attention.head_count":4,
                   "attention.head_count_kv":2}.items():
        fields["qwen2."+name] = pack("<II",4,v)
    shapes = {"token_embd.weight":(256,17),"output_norm.weight":(256,),"output.bias":(17,),
              "blk.0.attn_norm.weight":(256,),"blk.0.ffn_norm.weight":(256,)}
    if not tied:
        shapes["output.weight"] = (256,17)
    for key,n in (("q",256),("k",128),("v",128)):
        shapes[f"blk.0.attn_{key}.weight"] = (256,n)
        shapes[f"blk.0.attn_{key}.bias"] = (n,)
    for key in ("attn_output","ffn_gate","ffn_up","ffn_down"):
        shapes[f"blk.0.{key}.weight"] = (256,256)
    header = pack("<4sIQQ",b"GGUF",3,len(shapes),len(fields))
    header += b"".join(string(k)+v for k,v in fields.items())
    payload = bytearray()
    for name,dims in shapes.items():
        payload.extend(bytes(-len(payload)%32))
        k = kind if len(dims)==2 else 0
        header += string(name)+pack("<I",len(dims))+pack("<"+"Q"*len(dims),*dims)+pack("<IQ",k,len(payload))
        if name.endswith("_norm.weight"):
            payload.extend(pack("<256f",*([1.]*256)))
        else:
            payload.extend(data(math.prod(dims),k))
    return header+bytes(-len(header)%32)+payload


def adapter(raw):
    rng = random.Random(77)
    payload = pack("<8sIIIf",b"SLIEOUT1",256,17,3,6.)+hashlib.sha256(raw).digest()+bytes(64)
    n = 3*(256+17)
    payload += pack("<"+str(n)+"f",*(rng.uniform(-.1,.1) for _ in range(n)))
    return payload+hashlib.sha256(payload).digest()


if __name__=="__main__":
    with tempfile.TemporaryDirectory() as tmp:
        model,head = Path(tmp)/"fixture.gguf",Path(tmp)/"fixture.slie"
        for i,kind in enumerate((0,1,30,6,8,12,14)):
            raw = fixture(kind,i%2==0)
            model.write_bytes(raw)
            head.write_bytes(adapter(raw))
            for extra in ([],[head]):
                print("kind",kind,"adapter",bool(extra),flush=True)
                subprocess.run([sys.argv[1],model,*extra],check=True,timeout=90)
            direction = [(-1 if j%2 else 1)*.03 for j in range(256)]
            body = pack("<8sIIIf",b"SLIEPOS1",256,17,1,1.)+hashlib.sha256(raw).digest()+bytes(64)
            body += pack("<273f",*direction,*([0.]*16+[1.]))
            head.write_bytes(body+hashlib.sha256(body).digest())
            subprocess.run([sys.argv[1],model,head],check=True,timeout=90)
            body = pack("<8sIIIf",b"SLIEPOS2",256,17,2,2.)+hashlib.sha256(raw).digest()+bytes(64)
            body += pack("<546f",*direction,*[-x for x in direction],1.,*([0.]*32),1.)
            head.write_bytes(body+hashlib.sha256(body).digest())
            subprocess.run([sys.argv[1],model,head],check=True,timeout=90)
            body = pack("<8sIIIf",b"SLIESGN1",256,17,2,2.)+hashlib.sha256(raw).digest()+bytes(64)
            body += pack("<546f",*direction,*[-x for x in direction],1.,*([0.]*32),-1.)
            head.write_bytes(body+hashlib.sha256(body).digest())
            subprocess.run([sys.argv[1],model,head],check=True,timeout=90)
            for minimum in (1e-5,100.):
                gated = b"SLIEGAT1"+body[8:]+pack("<If",0,minimum)
                head.write_bytes(gated+hashlib.sha256(gated).digest())
                subprocess.run([sys.argv[1],model,head],check=True,timeout=90)
        model.write_bytes(fixture(2,False))
        result = subprocess.run([sys.argv[1],model],capture_output=True,timeout=30)
        assert result.returncode==1 and b"unsupported device tensor" in result.stderr,result
