"""Run the native prompt gate on a fresh parent/child and exercise invalid bindings."""
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

trainer,bench,model=sys.argv[1:]


def run(parent,child,text,valid=False):
    result=subprocess.run([bench,model,parent,child],input=text,text=True,capture_output=True,timeout=60)
    if valid:
        assert result.returncode==0,result.stderr
        return [list(map(int,line.split())) for line in result.stdout.splitlines()]
    assert result.returncode==1 and result.stderr and not result.stdout,result


with TemporaryDirectory() as tmp:
    p,q=(Path(tmp)/name for name in ("parent","child"))
    for path,flags in ((p,[]),(q,["--parent",p])):
        subprocess.run([trainer,model,path,"--epochs","1",*flags],input=b"2 9707 11 17\n",
                       check=True,capture_output=True,timeout=60)
    long=" ".join(["7"]*66)
    text=f"P 5 6\nN {long}\n1 5 6\n0 {long}\n"
    before=p.read_bytes(),q.read_bytes()
    for bad in ["","P 5\n0 7\n","P 5\nN 5\n0 5\n","N 5\n1 5\n",
                "P 5\nN 7\n0 5\n","P 5\nN 7\n1 7\n","P -1\n","P 9999999999\n",
                "0 1x\n", "P 5\nN 7\nX 1\n"]:
        run(p,q,bad)
    run(q,p,text)
    rows=run(p,q,text,True)
    assert len(rows)==12
    for n,(i,mode,chosen,elapsed,*tokens) in enumerate(rows):
        assert i==n%2 and mode==[0,1,2,2,1,0][n//2] and chosen==1-i and elapsed>0
        assert 1<=len(tokens)<=8 and tokens==rows[i][4:]
    assert before==(p.read_bytes(),q.read_bytes())
