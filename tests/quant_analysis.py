"""Read-only compressed Llama analysis against pinned GGML and FP64 equations."""

import ctypes as ct
import json
import subprocess
import sys
import tempfile
from pathlib import Path

import mlx.core as mx
import numpy as np
from analysis_parity import reference
from dense_fixture import fixture
from slie_cpp.internal_debug import load_decoder

TYPES = {"Q5_0": 6, "Q8_0": 8, "Q4_K": 12, "Q6_K": 14}


def codec(library, kind):
    lib = ct.CDLL(str(library))
    quant = lib.ggml_quantize_chunk
    quant.argtypes = [
        ct.c_int,
        ct.c_void_p,
        ct.c_void_p,
        ct.c_int64,
        ct.c_int64,
        ct.c_int64,
        ct.c_void_p,
    ]
    quant.restype = ct.c_size_t
    size = lib.ggml_row_size
    size.argtypes = [ct.c_int, ct.c_int64]
    size.restype = ct.c_size_t
    unpack = getattr(lib, "dequantize_row_q" + kind[1:])
    unpack.argtypes = [ct.c_void_p, ct.c_void_p, ct.c_int64]
    unpack.restype = None
    dtype = TYPES[kind]

    def encode(x):
        rows, cols = x.shape
        assert x.dtype == np.float32 and x.flags.c_contiguous and cols % 256 == 0
        data = ct.create_string_buffer(rows * size(dtype, cols))
        written = quant(dtype, x.ctypes.data, data, 0, rows, cols, None)
        if written != len(data):
            raise ValueError("unexpected GGML block size")
        decoded = np.empty_like(x)
        unpack(data, decoded.ctypes.data, decoded.size)
        return data.raw, decoded

    return encode


def activation_codec(library, kind):
    # Matching ABI for the local GGML b13578 CPU traits (ggml-cpu.h).
    pack = ct.CFUNCTYPE(None, ct.c_void_p, ct.c_void_p, ct.c_int64)

    class Traits(ct.Structure):
        _fields_ = [
            ("from_float", pack),
            ("dot", ct.c_void_p),
            ("dot_type", ct.c_int),
            ("rows", ct.c_int64),
        ]

    cpu = ct.CDLL(str(library.with_name("libggml-cpu.dylib")))
    cpu.ggml_cpu_init.restype = None
    cpu.ggml_cpu_init()
    traits = cpu.ggml_get_type_traits_cpu
    traits.argtypes = [ct.c_int]
    traits.restype = ct.POINTER(Traits)
    dtype = traits(TYPES[kind]).contents.dot_type
    name = {8: "q8_0", 15: "q8_K"}[dtype]
    quant = traits(dtype).contents.from_float
    lib = ct.CDLL(str(library))
    unpack = getattr(lib, "dequantize_row_" + name)
    unpack.argtypes = [ct.c_void_p, ct.c_void_p, ct.c_int64]
    unpack.restype = None
    size = lib.ggml_row_size
    size.argtypes = [ct.c_int, ct.c_int64]
    size.restype = ct.c_size_t

    def convert(x):
        src = np.ascontiguousarray(x, dtype="<f4").reshape(-1, x.shape[-1])
        dst = np.empty_like(src)
        data = ct.create_string_buffer(size(dtype, src.shape[-1]))
        for row, out in zip(src, dst, strict=True):
            quant(row.ctypes.data, data, row.size)
            unpack(data, out.ctypes.data, row.size)
        return dst.reshape(x.shape).astype(float)

    return name, convert


def llama(build, path, tokens):
    raw = subprocess.check_output(
        [build / "reference_logits", path, *map(str, tokens)], timeout=60
    )
    values = np.frombuffer(raw, "<f4")
    assert values.shape == (32,) and np.isfinite(values).all()
    return values


def check(build, lib, root, kind, tied):
    encode = codec(lib, kind)
    activation_type, convert = activation_codec(lib, kind)
    rng = np.random.default_rng(3102)
    weights = {}

    def packed(name, dims):
        norm = len(dims) == 1
        x = rng.normal(1 if norm else 0, 0.045, dims[::-1]).astype("<f4")
        if norm:
            data = x.tobytes()
        else:
            data, x = encode(x)
        weights[name] = x.astype(float)
        return (0 if norm else TYPES[kind]), data

    def expanded(name, dims):
        assert weights[name].shape == dims[::-1]
        return 0, weights[name].astype("<f4").tobytes()

    model = root / "quant.gguf"
    twin = root / "expanded.gguf"
    model.write_bytes(fixture(width=256, tied=tied, encode=packed))
    twin.write_bytes(fixture(width=256, tied=tied, encode=expanded))
    net, config = load_decoder(model, root, build, analysis=True)
    assert config["architecture"] == "llama" and set(net.w) == set(weights)
    for name, expected in weights.items():
        np.testing.assert_array_equal(np.asarray(net.w[name]), expected, err_msg=name)
    trials = []
    for tokens in ([1], list(range(1, 29)), [3, 25, 1, 25, 4, 11, 3, 3, 1]):
        expected = reference(weights, tokens)
        slie = np.asarray(net.logits({}, tokens))
        twin_values = llama(build, twin, tokens)
        direct = llama(build, model, tokens)
        rounded = reference(weights, tokens, activation=convert)
        assert rounded.argmax() == direct.argmax()
        if expected.argmax() != direct.argmax():
            np.testing.assert_allclose(rounded, direct, rtol=0, atol=2e-5)
        for values in (slie, twin_values):
            np.testing.assert_allclose(values, expected, rtol=0, atol=2e-5)
            assert values.argmax() == expected.argmax()
        # Direct compressed kernels may also quantize activations. Report
        # their error separately from the exact weight-decode comparison.
        trials.append(
            {
                "length": len(tokens),
                "winner": int(expected.argmax()),
                "compressed_winner": int(direct.argmax()),
                "rounded_winner": int(rounded.argmax()),
                "rounded_vs_direct": float(abs(rounded - direct).max()),
                "reference_gap": float(np.diff(np.sort(expected)[-2:])[0]),
                "max_abs": {
                    key: float(abs(values - expected).max())
                    for key, values in (
                        ("slie", slie),
                        ("expanded", twin_values),
                        ("compressed", direct),
                    )
                },
            }
        )
    with mx.stream(mx.cpu):
        gradients = mx.grad(lambda w: net.logits(w, tokens)[5])(net.candidates)
    errors = []
    for name, g in gradients.items():
        grad = np.asarray(g)
        index = np.unravel_index(abs(grad).argmax(), grad.shape)

        def sample(step, name=name, index=index):
            changed = weights[name].copy()
            changed[index] += step
            return reference({**weights, name: changed}, tokens)[5]

        numerical = (sample(1e-5) - sample(-1e-5)) / 2e-5
        np.testing.assert_allclose(grad[index], numerical, rtol=2e-4, atol=1e-5)
        errors.append(float(abs(grad[index] - numerical)))
    assert len(errors) == 14
    return {
        "format": kind,
        "activation": activation_type,
        "tied": tied,
        "gradients": len(errors),
        "max_gradient_error": max(errors),
        "trials": trials,
        "compressed_elements": sum(x.size for x in weights.values() if x.ndim == 2),
    }


def run(build, lib, dest):
    results = []
    with tempfile.TemporaryDirectory() as folder:
        for kind in TYPES:
            for tied in (False, True):
                result = check(build, lib, Path(folder), kind, tied)
                results.append(result)
                print(kind, tied, result["max_gradient_error"], flush=True)
    with dest.open("x") as stream:
        json.dump(results, stream, indent=2)


if __name__ == "__main__":
    run(*map(Path, sys.argv[1:]))
