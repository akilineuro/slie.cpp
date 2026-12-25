"""Check actual GGUF bytes, all 12 updates, and rejection of invalid exports."""
from pathlib import Path
import numpy as np
import hashlib,subprocess,sys,json,tempfile


def tensors(path):
    output=subprocess.check_output(['build-base-debug/slie','inspect',path,'--tensors'],text=True)
    return {r[0]:r[1:] for r in (line.split() for line in output.splitlines()[1:])}


def raw(f,t):
    f.seek(int(t[-2]))
    data=f.read(int(t[-1]))
    assert len(data)==int(t[-1])
    return data


def run(root,name):
    original=Path('models/qwen.gguf')
    candidate=root/(name+'.gguf')
    digest=hashlib.sha256(candidate.read_bytes()).hexdigest()
    assert digest==(root/(name+'.sha256')).read_text().strip()
    assert hashlib.sha256(original.read_bytes()).hexdigest()=='1d9614638d18024d0fbb36575a15f1302a3adf044df10345688ec4f6e1c4ff32'
    a,b=map(tensors,[original,candidate])
    assert a.keys()==b.keys() and len(a)==291
    changes={}
    with original.open('rb') as src,candidate.open('rb') as dst:
        for key,t in a.items():
            u=b[key]
            assert t[1:3]==u[1:3]
            data=raw(dst,u)
            path=root/name/(key+'.bin')
            if not path.exists():
                assert t[0]==u[0] and data==raw(src,t)
                continue
            base=np.fromfile(root/'weights'/(key+'.bin'),'<f4')
            delta=np.fromfile(path,'<f4')
            updated=np.frombuffer(data,'<f4')
            assert u[0]=='F32' and np.array_equal(updated,base+delta)
            assert np.isfinite(updated).all() and np.any(updated!=base)
            changes[key]=dict(elements=len(updated),relative_l2=float(np.linalg.norm(delta)/np.linalg.norm(base)))
    assert set(changes)=={f'blk.{i}.attn_{k}.weight' for i in range(17,21) for k in ('q','v','output')}
    with tempfile.TemporaryDirectory() as tmp:
        work=Path(tmp)
        tool='build-base-debug/slie-attention-weights'
        for case in ['empty','short','nan','invalid','exists']:
            d=work/case
            d.mkdir()
            target=work/'output.gguf'
            tensor_file='blk.19.attn_q.weight.bin'
            if case=='short':
                (d/tensor_file).write_bytes(b'bad')
            if case=='nan':
                np.full(896*896,np.nan,dtype='<f4').tofile(d/tensor_file)
            if case=='invalid':
                np.zeros(896,dtype='<f4').tofile(d/'output_norm.weight.bin')
            if case=='exists':
                target.write_bytes(b'keep')
                np.zeros(896*896,dtype='<f4').tofile(d/tensor_file)
            process=subprocess.run([tool,original,d,target],capture_output=True)
            assert process.returncode and process.stderr
            assert target.read_bytes()==b'keep' if case=='exists' else not target.exists()
    metadata=dict(sha256=digest,bytes=candidate.stat().st_size,untouched=len(a)-len(changes),changes=changes)
    (root/(name+'.manifest.json')).write_text(json.dumps(metadata,indent=2))
    print(digest,len(changes),sum(v['elements'] for v in changes.values()))


if __name__=='__main__':
    run(Path(sys.argv[1]),sys.argv[2])
