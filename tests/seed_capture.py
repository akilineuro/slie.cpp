"""Check bounded multi-seed fits, create-only outputs, and independent recipes."""
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory


def test(tool,model):
    with TemporaryDirectory() as tmp:
        base = Path(tmp)/"trial.slie"
        sibling = Path(str(base)+".seed-0")
        flags = ["--share-prefix","--pair-windows","--phase-times","--target-init"]
        rows = b"keep 2 9707 9707 20\nspan 3 9707 9707 14 42\nspan 3 9707 9707 15 43\n"

        def call(out,*args,fail=None,data=rows):
            p = subprocess.run([tool,model,out,*flags,*args],input=data,capture_output=True,timeout=120)
            if fail is not None:
                if p.returncode!=1 or fail not in p.stderr or p.stdout or out.exists():
                    raise AssertionError(p)
                return
            if p.returncode or not out.is_file():
                raise AssertionError(p)
            lines = p.stdout.decode().splitlines()
            fields = dict(v.split("\t") for v in lines)
            if len(fields)!=len(lines):
                raise AssertionError("duplicate fields")
            return fields

        for opts,error in (
            (["--also-seed","42"],b"duplicate training seed"),
            (["--also-seed","1","--seed","1"],b"duplicate training seed"),
            (["--also-seed","1"]*2,b"duplicate training seed"),
            (["--also-seed","4294967296"],b"unsigned integer"),
            (["--also-seed","-1"],b"unsigned integer"),
            (["--also-seed"],b"missing option"),
            (sum((["--also-seed",str(i)] for i in range(8)),[]),b"at most eight")):
            call(base,*opts,fail=error)
        call(base,"--also-seed","0",data=b"span 3 9707 9707 14 42\n",fail=b"incomplete window")
        pair = b"span 1 9707"+b" 42"*32+b"\nspan 1 9707"+b" 43"*32+b"\n"
        call(base,data=pair[:-1]+b" 44\n",fail=b"oversized window pair")
        call(base,data=pair*4+b"span 1 9707 42\n",fail=b"too many selected rows")
        call(base,data=pair*4+b"fit 42 9707\n",fail=b"too many selected rows")
        sibling.write_bytes(b"original")
        call(base,"--also-seed","0",fail=b"output already exists")
        if sibling.read_bytes()!=b"original":
            raise AssertionError("existing output overwritten")
        sibling.unlink()
        sibling.symlink_to(Path(tmp)/"missing")
        call(base,"--also-seed","0",fail=b"output already exists")
        if not sibling.is_symlink() or sibling.exists():
            raise AssertionError("symlink followed")
        sibling.unlink()
        result = call(base,"--also-seed","0")
        if int(result["phase_end_ns"])>int(result["seed_0_phase_optimization_ns"]):
            raise AssertionError("overlapping optimizers")
        for seed,path,tag in ((42,base,""),(0,sibling,"seed_0_")):
            single = Path(tmp)/str(seed)
            separate = call(single,"--seed",str(seed))
            if single.read_bytes()!=path.read_bytes():
                raise AssertionError("adapter differs from standalone fit")
            for key,val in separate.items():
                if key.startswith("phase_"):
                    continue
                field = key if key in ("shared_prefix","processed_tokens","target_init") else tag+key
                if result[field]!=val:
                    raise AssertionError((field,val,result[field]))
        if result["recipe_id"]==result["seed_0_recipe_id"]:
            raise AssertionError("seed not bound to recipe")


if __name__=="__main__":
    test(*sys.argv[1:])
