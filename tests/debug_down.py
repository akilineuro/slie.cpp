"""Local archived integration fixture. Check malformed probes, exact endpoints and immutable output."""
import csv
import io
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

exe = sys.argv[1]
model = "models/qwen.gguf"
parent = "runs/compact-01/24.slie"
child = "runs/operation-prefix-01/child.slie"
root = Path("runs/debug-books-01")
probe = (root/"input.txt").read_bytes()


def invoke(args,stdin=probe,ok=False):
    p = subprocess.run([exe,model,*args],input=stdin,capture_output=True,timeout=90)
    if p.returncode!=(0 if ok else 1) or (not ok and (p.stdout or not p.stderr)):
        raise AssertionError((args,p.returncode,p.stderr[:200]))
    return p.stdout


args = [parent,child,"int4","2048"]
for row in (b"2081 1 1 0",b"2 1 2 5",probe+b"-1\n",probe+b"151936\n"):
    invoke(args,row)
invoke([child,parent,"int4","2048"])
invoke([parent,child,"int4","1"])
invoke([parent,child,"fp8","2048"])
with TemporaryDirectory() as tmp:
    path = Path(tmp)/"repair.slie"
    for column,units in ((23,6),(28,6),(26,8),(26,-1)):
        invoke([parent,child,"--save",str(column),str(units),path])
        assert not path.exists()
    save = [parent,child,"--save","26","6",path]
    invoke(save,ok=True)
    before = path.read_bytes()
    invoke(save)
    assert path.read_bytes()==before==(root/"101/repair.slie").read_bytes()
    out = invoke(args,ok=True)
    assert out==(root/"101.tsv").read_bytes()
    rows = {r["probe"]:r for r in csv.DictReader(io.StringIO(out.decode()),delimiter="\t") if r["stage"]=="output"}
    assert {i for i in range(16) if rows[f"mask-{i}"]["top"]=="220"}=={5,7,13,15}
    print("All 16 subset decisions, saved repair, input and overwrite checks passed")
