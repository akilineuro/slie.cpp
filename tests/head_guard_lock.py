"""Validate the learned lock against the two original-relative delta directories."""
from pathlib import Path
import sys,tempfile,json
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'experiments'))
from head_guard_lock import apply,load,derive

r=Path('runs/head-guard-01')
before=load(Path('runs/head-bake-01/SLIE-Qwen-R2'))
after=load(r/'SLIE-Qwen-R3b')
lock=json.loads((r/'lock.json').read_text())
assert lock==derive(before,after)
assert sum(map(len,lock['flat_indices'].values()))==16477
with tempfile.TemporaryDirectory() as tmp:
    for j,bad in enumerate([[-1],[0,0],[1.5],[1000000]]):
        test=json.loads((r/'lock.json').read_text())
        test['flat_indices'][sorted(before)[0]]=bad
        try:
            apply(before,test,Path(tmp)/str(j))
        except ValueError:
            pass
        else:
            raise AssertionError(bad)
    for j in range(2):
        dest=Path(tmp)/f'pass{j}'
        apply(before,lock,dest)
        for key,x in load(dest).items():
            assert np.array_equal(x,after[key])
print('Mask offsets, zeroed coordinates, retained deltas and repeated application passed')
