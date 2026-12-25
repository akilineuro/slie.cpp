"""Cross-check the pinned trusted model with llama.cpp b13578's GGUF API."""
import csv
import ctypes as c
import io
import math
import subprocess
import sys

exe, path, library = sys.argv[1:]
lib = c.CDLL(library)
ptr, i64, size = c.c_void_p, c.c_int64, c.c_size_t


class Params(c.Structure):
    _fields_ = [("no_alloc", c.c_bool), ("ctx", ptr)]


def bind(name, result, *args):
    fn = getattr(lib, name)
    fn.restype, fn.argtypes = result, args
    return fn


def inspect(*args):
    return subprocess.check_output([exe, "inspect", path, *args], text=True)


summary = dict(line.split(": ", 1) for line in inspect().splitlines() if ": " in line)
rows = list(csv.DictReader(io.StringIO(inspect("--tensors")), delimiter="\t"))
ctx = bind("gguf_init_from_file", ptr, c.c_char_p, Params)(path.encode(), Params(True, None))
assert ctx
try:
    for label, fn in [("Metadata entries", "n_kv"), ("Tensors", "n_tensors"),
                      ("Data offset", "data_offset"), ("Alignment", "alignment")]:
        assert int(summary[label]) == bind("gguf_get_" + fn, size, ptr)(ctx)
    assert len(rows) == int(summary["Tensors"])
    for i, row in enumerate(rows):
        def tensor(key, result):
            return bind("gguf_get_tensor_" + key, result, ptr, i64)(ctx, i)

        assert row["name"] == tensor("name", c.c_char_p).decode(), row
        dims = list(map(int, row["shape"].split("x")))
        assert dims + [1] * (4 - len(dims)) == tensor("ne", c.POINTER(i64))[:4], row
        assert int(row["elements"]) == math.prod(dims)
        assert int(row["offset"]) == int(summary["Data offset"]) + tensor("offset", size), row
        assert int(row["bytes"]) == tensor("size", size), row
        name = bind("ggml_type_name", c.c_char_p, c.c_int)(tensor("type", c.c_int))
        assert row["type"] == name.decode().upper(), row
    print(f"Matched {len(rows)} tensors against GGML")
finally:
    bind("gguf_free", None, ptr)(ctx)
