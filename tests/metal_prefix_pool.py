"""Compare all target formats against independent prefix pools on the same GGUF."""
from pathlib import Path
import subprocess
import sys
import tempfile

trainer, model = sys.argv[1:]
separate = "--separate-metal-prefix"


def row(*values):
    return (" ".join(map(str,values))+"\n").encode()


def check_case(folder, fmt, formats, common, long_guard, legacy=False):
    # The suffixes diverge after 'common'. One side needs an extra page.
    left = [9707]*common+[23]*(1 if long_guard else 66)
    right = [9707]*common+[11]*(66 if long_guard else 1)
    body = b"".join(row("keep" if legacy else "keep-"+f,len(right),*right) for f in formats)
    body += row("span-at",len(left),len(left),*left,42,19)
    flags = ["--share-prefix","--metal-targets",fmt,"--phase-times",
             "--metal-int4-replay" if legacy else "--metal-replay"]
    page = common // 64 * 64
    results = []
    for isolated in (True,False):
        path = folder / str(isolated)
        p = subprocess.run([trainer,model,path,*flags,*([separate] if isolated else [])],
                           input=body,capture_output=True,timeout=90)
        if b"Metal device unavailable" in p.stderr:
            sys.exit(77)
        assert p.returncode == 0, p.stderr
        info = dict(s.split("\t") for s in p.stdout.decode().splitlines())
        saved = page if fmt in formats and not isolated else 0
        assert int(info.pop("prefix_tokens_saved")) == saved
        assert int(info.pop("prefix_tokens_warmed")) == page*(1+len(set(formats)))-saved
        assert int(info["protected_rows"]) == len(formats)*2
        assert int(info["shared_prefix"]) == common
        results.append(({k:v for k,v in info.items() if not k.startswith("phase_")},path.read_bytes()))
        path.unlink()
    assert results[0] == results[1], (fmt, formats, common)


with tempfile.TemporaryDirectory() as tmp:
    folder = Path(tmp)
    for opts in ([separate], [separate,"--metal-targets","int4","--metal-replay"],
                 [separate,separate,"--metal-targets","int4","--metal-replay","--share-prefix"]):
        path = folder / "rejected"
        p = subprocess.run([trainer,model,path,*opts],input=b"keep-int4 2 11 12\nspan-at 2 2 11 13 42\n",
                           capture_output=True,timeout=20)
        assert p.returncode == 1 and not p.stdout and not path.exists()
    for i,fmt in enumerate(("int4","int8","bf16","fp32")):
        # Mixed order and repeated INT4 rows must not alter projection order.
        check_case(folder,fmt,("fp32","int4","bf16","int8","int4"),65,bool(i%2))
    check_case(folder,"int4",("int4",),64,True,legacy=True)
    check_case(folder,"int4",("int4",),63,False)
    check_case(folder,"fp32",("int8",),128,False)
