"""Pinned Stories15M CLI regression and malformed tokenizer rejection."""
import hashlib
from pathlib import Path
import shutil
import struct
import subprocess
import sys
import tempfile

cli, filename, *backend = sys.argv[1:]
model = Path(filename)
digest = "61b50d457809a5194818fd22e6724b456cd7bb9a6264c52c8110684c53f3704a"


def verify():
    with model.open("rb") as f:
        h = hashlib.sha256()
        for chunk in iter(lambda: f.read(1024*1024), b""):
            h.update(chunk)
        assert h.hexdigest() == digest


def run(*args, data=None):
    return subprocess.check_output([cli, *args], input=data, timeout=60)


def reject(*args):
    result = subprocess.run([cli, *args], capture_output=True, timeout=60)
    assert result.returncode == 1 and not result.stdout and result.stderr, result


verify()
prompt = "Once upon a time, Once upon a time"
ids = [9038, 2501, 263, 931, 29892, 9038, 2501, 263, 931]
assert list(map(int,run("tokenize",model,prompt).split())) == ids
assert list(map(int,run("tokenize",model,"<s>"+prompt,"--special").split())) == [1,*ids]
assert run("tokenize-batch",model,data=b"\n68656c6c6f\nf09f90a3\n") == b"\n22172\n29871 243 162 147 166\n"
assert run("token-pieces",model,"2","3","258","22172") == (
    b"2\t1\t3c2f733e\n3\t0\t00\n258\t0\tff\n22172\t0\t2068656c6c6f\n")
# Independent llama.cpp and FP64 token sequence from tests/token_parity.py.
for args in ([prompt], ["<s>"+prompt,"--special"]):
    assert run("generate",model,*args,"--max-tokens","5",*backend) == b", there was a little"
for bad in ([""], ["hello","--max-tokens","128"], ["hello","--q8"],
            ["hello","--kv-format","int8"], ["hello","--adapter","unused"]):
    reject("generate",model,*bad,*backend)

if not backend:
    with tempfile.TemporaryDirectory() as tmp:
        copy = Path(tmp)/"bad.gguf"
        shutil.copyfile(model,copy)
        with copy.open("r+b") as f:
            header = f.read(727072)
            def change(offset, value):
                f.seek(offset)
                f.write(value)
                f.flush()
                reject("tokenize",copy,"hello")
                f.seek(offset)
                f.write(header[offset:offset+len(value)])
                f.flush()
            def array(key):
                return header.index(key)+len(key)+16
            change(array(b"tokenizer.ggml.scores"),struct.pack("<f",float("nan")))
            change(array(b"tokenizer.ggml.scores")-12,struct.pack("<I",5))
            change(array(b"tokenizer.ggml.token_type")+3*4,struct.pack("<i",1))
            change(header.index(b"<0x00>"),b"<0x01>")
            change(header.index(b"<0xFA>"),b"<0xZZ>")
            change(header.index(b"tokenizer.ggml.unknown_token_id")+len(b"tokenizer.ggml.unknown_token_id")+4,
                   struct.pack("<I",1))
            change(header.index(b"tokenizer.ggml.padding_token_id"),b"tokenizer.ggml.unknown_setting_")
            change(header.index(b"tokenizer.ggml.model")+len(b"tokenizer.ggml.model")+12,b"gpt2!")
verify()
