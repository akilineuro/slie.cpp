"""Malformed offline trace inputs must fail before producing a partial panel."""
import subprocess
import sys

exe,model=sys.argv[1:]
for shared,rows in [(0,""), (1,"2 11 12 13 1 2"), (0,"1 11 1 2"),
                    (0,"1 11 12 42 42"), (0,"1 11 12 42 99999999"),
                    (64,"65 "+"11 "*66+"1 2\n65 "+"12 "*66+"1 2")]:
    proc = subprocess.run([exe,"trace-choices",model,"int4",str(shared)],input=rows,
                          text=True,capture_output=True,timeout=30)
    if proc.returncode<=0 or proc.stdout or not proc.stderr:
        raise RuntimeError((shared,rows,proc))
