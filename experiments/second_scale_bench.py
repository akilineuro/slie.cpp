"""Compare scaled artifact creation only, using both original rank-24 fits."""
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
from time import perf_counter
from second_scale import ARMS, ROOT, GRID, artifact, r, check, control, LOW

TOOL = Path("build-grid/slie-scale-down")


def benchmark():
    for arm in ARMS:
        full = artifact(arm,1000)
        parent = control.PARENT if arm=="original" else LOW.parent/"800.slie"
        check(parent.read_bytes()[-32:]==full.read_bytes()[88:120],"parent")
        common = [TOOL,r.MODEL,full]
        args = ["--parent",parent]
        with TemporaryDirectory() as scratch:
            times,outputs = {},{}
            for mode in (("grid","single") if arm=="original" else ("single","grid")):
                root = Path(scratch)/mode
                if mode=="single":
                    root.mkdir()
                start = perf_counter()
                if mode=="grid":
                    output = subprocess.check_output([*common,root,"--grid",",".join(map(str,GRID[:-1])),*args],
                                                     timeout=120)
                else:
                    output = b"".join(subprocess.check_output([*common,root/f"{n}.slie",str(n),*args],timeout=60)
                                      for n in GRID[:-1])
                times[mode] = perf_counter()-start
                outputs[mode] = output
                check(all((root/f"{n}.slie").read_bytes()==artifact(arm,n).read_bytes() for n in GRID[:-1]),
                      "scaled bytes diverged")
            check(outputs["single"]==outputs["grid"],"metadata mismatch")
            print(arm,len(GRID)-1,times,flush=True)


if __name__=="__main__":
    benchmark()
