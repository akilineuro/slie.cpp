"""Check CPU residual trace boundaries and failure handling on the pinned Qwen GGUF."""
import csv
import io
import math
import subprocess
import sys

cli,model=sys.argv[1:]
cmd=[cli,"trace-layers",model]
depths=["0","1","12","24"]
def trace(text):
    result=subprocess.check_output([*cmd,*depths],input=text,text=True)
    rows=list(csv.DictReader(io.StringIO(result),delimiter="\t"))
    for row in rows:
        x=list(map(float,row["values"].split(",")))
        assert len(x)==896 and all(map(math.isfinite,x))
    return rows


for args,payload in [([],"0 1"),(["25"],"0 1"),(["0","0"],"0 1"),(["2","1"],"0 1"),
                     (["-1"],"0 1"),(["0"],""),(["0"],"0 1\n0 151936"),
                     (["0"],"0 1\n1 1"),(["0"],"0"+" 1"*65),(["0"],"0 7\n"*4097),
                     (["0"],"a"*(2**20+1))]:
    p=subprocess.run([*cmd,*args],input=payload,text=True,capture_output=True)
    assert p.returncode==1 and not p.stdout and p.stderr.startswith("slie:"),p

ids=" ".join(map(str,range(70)))
rows=trace(f"68 {ids}\n69 {ids}\n0 68 69\n")
expected=[(str(i),str(j),d) for i,span in enumerate((range(68,70),range(69,70),range(2)))
          for d in (*depths,"norm") for j in span]
assert [(r["row"],r["position"],r["depth"]) for r in rows]==expected
for j in range(5):
    assert rows[2*j+1]["values"]==rows[10+j]["values"]
embedding=subprocess.check_output([cli,"embed",model,"68","69"],text=True).splitlines()
for i,line in enumerate(embedding):
    assert rows[i]["values"]==rows[15+i]["values"]==",".join(line.split("\t")[1:])
    assert rows[2+i]["values"]!=rows[17+i]["values"]
