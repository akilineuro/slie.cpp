"""Exercise both calibration passes with free, unforced decoding."""
import subprocess
import sys

cli,model = sys.argv[1:]
source = '"def f(a,b): return"'
donor = '"def g(x,y): return"'
header = f'220 29242 "" {source} {donor} '


def run(data, valid=True):
    p = subprocess.run([cli,model],input=header+data,text=True,capture_output=True,timeout=60)
    if valid!=(p.returncode==0):
        raise RuntimeError(p.stderr or 'invalid command accepted')
    return [line.split() for line in p.stdout.splitlines()]


first = run(f'0 -1\n-1 -1 0 {source}\n49 -1 1 {source}\n71 -1 1 {source}\n')
aligned = run(f'3 49\n-1 -1 0 {source}\n45 8 0 {source}\n45 8 1 {source}\n')
if first[:2]!=aligned[:2] or first[0]!=first[2] or first[3][2:]!=aligned[2][2:]:
    raise RuntimeError('capture or alignment changed free replay')
if aligned[2]!=aligned[3] or aligned[4][2:5]!=aligned[2][2:5]:
    raise RuntimeError('zero or delayed injection changed earlier decisions')
if max(abs(float(x)-float(y)) for x,y in zip(first[1][:2],first[4][:2]))>0.001:
    raise RuntimeError('last residual did not recover donor scores')
run(f'0 -1\n49 8 1 {source}\n',False)
run(f'0 -1\n72 -1 1 {source}\n',False)
