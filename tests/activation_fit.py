"""Check both exporters, overwrite refusal and the data-dependent rank-two layout."""
from pathlib import Path
import subprocess
import sys
import tempfile
import struct
import hashlib

fit,cli,model=sys.argv[1:]


def inspect(path,name):
    lines=subprocess.check_output([cli,'weights',path,name,'0','4'],text=True).splitlines()[1:]
    return [float(s.split()[1]) for s in lines]


with tempfile.TemporaryDirectory() as tmp:
    root=Path(tmp)
    factors=root/'update'
    for name,width in [('blk.15.attn_output.weight',896),('blk.23.ffn_down.weight',4864)]:
        dest=root/name
        command=[fit,model,factors]
        if width==4864:
            command.append(root/'adapter')
        command.append(dest)
        data=bytearray(4*(2*width+2*896))
        factors.write_bytes(data[:-1])
        if subprocess.run(command,capture_output=True).returncode==0 or dest.exists():
            raise RuntimeError('truncated factors accepted')
        struct.pack_into('<f',data,4,0.25)
        struct.pack_into('<f',data,4*(width if width==896 else 2*width),0.5)
        factors.write_bytes(data)
        sha=subprocess.check_output(command,text=True).strip()
        if sha!=hashlib.sha256(dest.read_bytes()).hexdigest():
            raise RuntimeError('export hash')
        expected=inspect(model,name)
        expected[1]+=0.125
        if max(abs(x-y) for x,y in zip(expected,inspect(dest,name),strict=True))>1e-6:
            raise RuntimeError('wrong update')
        if subprocess.run(command,capture_output=True).returncode==0:
            raise RuntimeError('existing file overwritten')
        dest.unlink()
