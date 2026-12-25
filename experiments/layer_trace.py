"""Trace frozen Qwen residuals locally, stopping before the target operator."""
import argparse
import hashlib
from pathlib import Path
import subprocess
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from experiments.wording import exp,read,records
from experiments.wording_readout import validate

DEPTHS = ("0","4","8","12","16","20","24")
POSITIONS = ("instruction","return","first_piece","operand")


def positions(row):
    n,stop = row["prompt_tokens"],row["first"]
    if row["ids"][n-3:n]!=[14442,262,470] or stop-n not in (1,2):
        raise ValueError("unexpected instruction or operand boundary")
    return dict(zip(POSITIONS,(n-3,n-1,n,stop-1),strict=True))


def capture(source,out,model,build,audit):
    data = read(source,"protocol")
    validate(data)
    with model.open("rb") as f:
        if hashlib.file_digest(f,"sha256").hexdigest()!=data["model"]:
            raise ValueError("wrong model")
    if any(data[k]!=v for k,v in records(model,build).items()):
        raise ValueError("different tokenization")
    payload = exp.lines([[positions(r)["instruction"],*r["ids"][:r["first"]]] for r in data["rows"]])
    command = [build/"slie","trace-layers",model,*DEPTHS]
    path = out/"trace.tsv"
    if audit:
        import tempfile
        with tempfile.TemporaryFile() as f:
            subprocess.run(command,input=payload.encode(),stdout=f,check=True,timeout=900)
            f.seek(0)
            with path.open("rb") as saved:
                if hashlib.file_digest(f,"sha256").digest()!=hashlib.file_digest(saved,"sha256").digest():
                    raise ValueError("non-reproducible trace")
    else:
        with path.open("xb") as f:
            subprocess.run(command,input=payload.encode(),stdout=f,check=True,timeout=900)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    for key in ("source","out"):
        parser.add_argument(key,type=Path)
    parser.add_argument("--model",type=Path,default=Path("models/qwen.gguf"))
    parser.add_argument("--build",type=Path,default=Path("build"))
    parser.add_argument("--audit",action="store_true")
    capture(**vars(parser.parse_args()))
