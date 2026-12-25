"""Exercise offline adapter consolidation on the pinned Qwen GGUF. No persistent exports."""
from pathlib import Path
import hashlib
import subprocess
import sys
import tempfile

down = sys.argv[1]=="--final-down"
cli, fit, merge, compare, model, *reference = sys.argv[2 if down else 1:]
prompt = "def fixed_value():\n    return"
answer = " False"
if down:
    prompt = ('def mask_quail(incoming_mask, outgoing_mask):\n'
              '    """Return an integer representing the non-overlapping parts of the two bit sets."""\n'
              '    return incoming_mask')
    answer = " ^"


def run(*args, stdin=None):
    result = subprocess.run(args, input=stdin, capture_output=True, timeout=300)
    if result.returncode:
        raise AssertionError((args, result.returncode, result.stdout[-1500:], result.stderr[-1500:]))
    return result.stdout


def checksum(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(4 << 20), b""):
            h.update(block)
    return h.hexdigest()


def token_ids(text):
    return run(cli, "tokenize", model, text).split()


def predict(path, *flags):
    return run(cli, "generate", path, prompt, "--max-tokens", "1", "--q8", *flags)


with tempfile.TemporaryDirectory() as tmp:
    root = Path(tmp)
    base = checksum(model)
    adapter = root/"synthetic.slie"
    tokens = token_ids(prompt+answer)
    assert tokens[:-1] == token_ids(prompt)
    payload = b" ".join([str(len(tokens)-1).encode(), *tokens])+b"\n"
    if down:
        payload = b" ".join([b"fit",tokens[-1],*tokens[:-1]])+b"\n"
        run(fit, model, adapter, stdin=payload)
    else:
        run(fit, model, adapter, "--epochs", "20", stdin=payload)
    assert predict(model) != answer.encode()
    assert predict(model, "--final-down" if down else "--adapter", adapter) == answer.encode()
    options = ["--final-down"] if down else []
    for fmt in (["mixed","down-q8","f32","q8_0"] if down else ["mixed","head-q8","f32","q8_0"]):
        path = root/(fmt+".gguf")
        info = dict(line.split("\t") for line in run(merge, model, adapter, path, *options,
                                                     "--format", fmt).decode().splitlines())
        assert checksum(path) == info["gguf_sha256"]
        assert info["adapter_id"] == adapter.read_bytes()[-32:].hex()
        print(fmt, path.stat().st_size, info["gguf_sha256"], flush=True)
        print(run(compare, model, adapter, path).decode(), end="", flush=True)
        assert predict(path) == answer.encode()
        if reference:
            forward, lib, completion = reference
            print(run(sys.executable, Path(__file__).with_name("reference.py"), cli, path, lib).decode(), end="")
            print(run(forward, path, *([path] if fmt == "f32" else [])).decode(), end="")
            actual = run(completion, "-m", path, "-c", "512", "-ngl", "0", "-no-cnv", "-p", prompt,
                         "-n", "1", "--temp", "0", "--no-display-prompt", "--no-warmup", "--offline")
            assert actual.removesuffix(b"\n\n") == answer.encode(), actual
            print("llama.cpp learned token matched", flush=True)
        path.unlink()
    assert checksum(model) == base
