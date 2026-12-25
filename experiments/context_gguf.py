"""Append one aligned FFN tile to the pinned Qwen GGUF, retaining original blocks."""
import json
import struct
import tempfile
from pathlib import Path
import numpy as np
from learn_subjects import MODEL, ORIGINAL, digest, pack, tensors


def q4_tile(x):
    # One signed uniform scale per 256 elements. All eight scale/min pairs are 1.
    assert x.shape==(896,256) and np.isfinite(x).all()
    scale=(np.abs(x).max(1)/7).astype('<f2')
    q=np.rint(x/np.maximum(scale.astype('f')[:,None],1e-10)).clip(-8,7).astype('i2')+8
    data=np.zeros((896,144),dtype='u1')
    data[:,:4]=np.stack([scale,8*scale],axis=1).astype('<f2').view('u1')
    data[:,4:12]=1
    data[:,12:16]=17
    q=q.reshape(896,4,2,32)
    data[:,16:]=(q[:,:,0]+16*q[:,:,1]).reshape(896,-1)
    return data.tobytes()


def export(root):
    if digest(MODEL)!=ORIGINAL:
        raise ValueError('unexpected parent')
    target=root/'context.gguf'
    extra=np.load(root/'neurons.npz')
    entries=tensors(MODEL)
    start=min(int(t[-2]) for t in entries.values())
    with MODEL.open('rb') as src,tempfile.TemporaryDirectory(dir=root) as tmp:
        header=bytearray(src.read(start))
        marker=b'qwen2.feed_forward_length'+struct.pack('<II',4,4864)
        assert header.count(marker)==1
        struct.pack_into('<I',header,header.index(marker)+len(marker)-4,5120)
        path=Path(tmp)/'staged.gguf'
        with path.open('w+b') as out:
            out.write(header)
            for name,t in sorted(entries.items(),key=lambda p:int(p[1][-2])):
                off,size=map(int,t[-2:])
                dims=list(map(int,t[1].split('x')))
                key=struct.pack('<Q',len(name))+name.encode()+struct.pack('<I',len(dims))
                assert header.count(key)==1
                p=header.index(key)+len(key)
                ptr=p+8*len(dims)+4
                assert struct.unpack_from('<Q',header,ptr)[0]==off-start
                struct.pack_into('<Q',header,ptr,out.tell()-start)
                src.seek(off)
                buf=src.read(size)
                if name.endswith(('.ffn_gate.weight','.ffn_up.weight')):
                    assert dims==[896,4864] and t[0]=='Q5_0'
                    struct.pack_into('<Q',header,p+8,5120)
                    part='gate' if 'gate' in name else 'up'
                    buf+=pack(extra[part]) if name.startswith('blk.23.') else bytes(256*616)
                elif name.endswith('.ffn_down.weight'):
                    assert dims==[4864,896]
                    struct.pack_into('<Q',header,p,5120)
                    width={'Q4_K':144,'Q6_K':210}[t[0]]
                    ext=q4_tile(extra['down']) if name.startswith('blk.23.') else bytes(896*width)
                    buf=np.concatenate([np.frombuffer(buf,'u1').reshape(896,19*width),
                                        np.frombuffer(ext,'u1').reshape(896,width)],axis=1).tobytes()
                out.write(buf)
                out.write(bytes(-out.tell()%32))
            out.seek(0)
            out.write(header)
        table=tensors(path)
        assert table.keys()==entries.keys()
        with path.open('rb') as dst:
            for name,t in entries.items():
                src.seek(int(t[-2]))
                dst.seek(int(table[name][-2]))
                before=src.read(int(t[-1]))
                after=dst.read(int(table[name][-1]))
                if name.endswith('.ffn_down.weight'):
                    after=np.frombuffer(after,'u1').reshape(896,20,-1)[:,:19].tobytes()
                elif name.endswith(('.ffn_gate.weight','.ffn_up.weight')):
                    after=after[:len(before)]
                if before!=after:
                    raise ValueError(name)
        target.hardlink_to(path)
    manifest=dict(parent=ORIGINAL,sha256=digest(target),bytes=target.stat().st_size,
                  training=digest(root/'training.json'),inputs=digest(root/'features.bin'),
                  unchanged_original_tensors=len(table),added_active_units=len(extra['tokens']))
    (root/'manifest.json').write_text(json.dumps(manifest,indent=2))
    print(manifest)


if __name__=='__main__':
    import sys
    export(Path(sys.argv[1]))
