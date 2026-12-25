"""Offline score overlays must match mixed GGUF export without touching the parent."""
from pathlib import Path
from struct import pack
import subprocess
import sys
import tempfile

from gguf_fixture import fixture

cli, bridge = sys.argv[1:]
with tempfile.TemporaryDirectory() as tmp:
    root = Path(tmp)
    parent = root/"model.gguf"
    # Vary output rows so a changed projection can affect the reported loss.
    source = fixture()[:-48]+pack("<12f",1,0,0,0,0,1,0,0,0,0,1,0)
    parent.write_bytes(source)
    folder = root/"deltas"
    folder.mkdir()
    name = "blk.0.attn_v.weight"
    other = "blk.0.ffn_down.weight"
    (folder/(name+".bin")).write_bytes(pack("<8f",2,*([0]*7)))
    (folder/(other+".bin")).write_bytes(pack("<24f",*([0]*23),3))
    candidate = root/"candidate"
    subprocess.run([bridge,parent,folder,candidate,"--internal"],check=True)
    payload = f"2\n{name} 1\n0 1073741824\n{other} 1\n23 1077936128\n"
    rows = "2 0 1 2 0\n"
    cmd = [cli,"score",parent,"--batch-ids","--details"]
    for flags in ([],["--serial"],["--q8"],["--q8","--serial"]):
        def run(model, text, *extra):
            return subprocess.check_output([cli,"score",model,*cmd[3:],*flags,*extra],
                                           input=text,text=True)
        expected = run(candidate,rows)
        assert expected != run(parent,rows)
        assert expected == run(parent,payload+rows,"--preview-deltas")
        assert run(parent,rows)==run(parent,f"1\n{name} 0\n"+rows,"--preview-deltas")
    for bad in ("0\n","1\noutput.weight 0\n",f"1\n{name} 1\n8 0\n",
                f"1\n{name} 1\n3 2143289344\n", f"2\n{name} 0\n{name} 0\n",
                f"1\n{name} 2\n2 1\n2 1\n",f"1\n{name} 2\n3 0\n1 1\n"):
        r = subprocess.run([*cmd,"--preview-deltas"],text=True,input=bad+rows,capture_output=True)
        assert r.returncode and not r.stdout
    assert parent.read_bytes()==source

    # Prompt-only replay must follow its own winners and never borrow a preceding row.
    for flags in ([],["--q8"]):
        def generate(model,text,*extra):
            return subprocess.check_output([cli,"preview-ids",model,"5",*flags,*extra],
                                           text=True,input=text)
        prompts = "0 1\n2\n0 1\n"
        expected = generate(candidate,prompts)
        assert expected==generate(parent,payload+prompts,"--preview-deltas")
        assert expected.splitlines()[0]==expected.splitlines()[2]
        for prompt,line in zip(prompts.splitlines(),expected.splitlines(),strict=True):
            ids = prompt.split()
            assert len(line.split())==5
            # Score the actual generated continuation in single-request order.
            batch = f"{len(ids)} {prompt} {line}\n"
            trace = subprocess.check_output([cli,"score",candidate,"--batch-ids","--serial",
                                             "--details",*flags],input=batch,text=True)
            assert [r.split()[3] for r in trace.splitlines()[1:]]==line.split()
        assert generate(parent,prompts)==generate(parent,f"1\n{name} 0\n"+prompts,"--preview-deltas")
    for n,bad,flags in (("0","0\n",[]),("65","0\n",[]),("8","0 1\n",[]),
                        ("2","0\n3\n",[]),("1","",[]),("1","0\n\n",[]),
                        ("1","0\n",["--q8","--q8"]),("1","0\n",["--adapter"]),
                        ("1","0\n",["--preview-deltas"]),("2","1\n"*2049,[])):
        result = subprocess.run([cli,"preview-ids",parent,n,*flags],text=True,input=bad,capture_output=True)
        assert result.returncode and not result.stdout
    assert parent.read_bytes()==source
