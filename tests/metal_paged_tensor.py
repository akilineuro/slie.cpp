"""Native shader compilation from Python plus paged tensor score parity."""

import ctypes
import math
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "python"))
from slie_cpp import Engine


def capture(engine, prefix, pages, precision, kv):
    before = engine.metal_dispatch_profile(True, gate_width=True)
    engine.set_metal_prefill_pages(pages)
    key = engine.submit(prefix + " test" * 1025, 4)
    if engine.tick() or engine.prompt_progress()[key] != pages * 64:
        raise AssertionError("wrong intermediate page count")
    after = engine.metal_dispatch_profile(False, gate_width=True)
    delta = {k: after[k] - before[k] for k in after}
    if delta["commands"] != 1 or delta["gpu_ns"] <= 0 or delta["missing"]:
        raise AssertionError(f"missing timed GPU command {delta}")
    counts = tuple(
        delta[k]
        for k in (
            "tensor_linear",
            "tensor_swiglu",
            "flash_tensor",
            "flash_packed",
            "flash",
            "causal",
        )
    )
    # Original Qwen has 24 layers with five eligible projections per layer.
    expected = (120, 24, 24, 0, 0, 0)
    if precision == "fp32":
        expected = (0, 0, 0, 0, 0, 24)
    elif kv == "int4":
        expected = (0, 0, 0, 24, 0, 0)
    wide = os.environ.get("SLIE_METAL_TENSOR_GATE_128") == "1"
    if delta["tensor_swiglu128"] != (expected[1] if wide else 0):
        raise AssertionError("unexpected gate width")
    if counts != expected:
        raise AssertionError(f"unexpected {precision}/{kv} dispatches {counts}")
    print(precision, kv, pages, *counts, f"wide={delta['tensor_swiglu128']}")
    result = []
    for _ in range(20):
        for event in engine.tick(watch=tuple(range(0, 128000, 4000))):
            if (
                event.id != key
                or event.cached_tokens != 128
                or len(event.logits) != 32
                or not all(map(math.isfinite, event.logits))
            ):
                raise AssertionError("invalid paged tensor event")
            result.append((event.token, event.logits))
            if event.finish:
                if len(result) != 4 or engine.stats()["reserved"] != 128:
                    raise AssertionError("unexpected finish or KV reservation")
                if engine.metal_dispatch_profile(False, gate_width=True) != after:
                    raise AssertionError("disabled profiling collected further ticks")
                return result
    raise AssertionError("stalled paged tensor request")


def check_counters(engine, prefix, precision, kv):
    # The legacy C call must still write exactly 14 fields, even after a wide dispatch.
    snapshot = engine.metal_dispatch_profile(False, gate_width=True)
    marker = 0xF0E0D0C0B0A09080
    fields = (ctypes.c_uint64 * 15)(*([marker] * 15))
    with engine._lock:
        if engine._lib.slie_metal_dispatch_profile(engine._ptr, False, fields):
            raise AssertionError("legacy profile read failed")
    if fields[14] != marker or fields[:14] != list(snapshot.values())[:14]:
        raise AssertionError("legacy dispatch profile changed")

    # The same enabled pipeline must report no 128-row work for one 64-token page.
    engine.set_metal_prefill_pages(1)
    before = engine.metal_dispatch_profile(True, gate_width=True)
    key = engine.submit(prefix + " test" * 65, 1)
    if engine.tick() or engine.prompt_progress()[key] != 64:
        raise AssertionError("expected one intermediate page")
    after = engine.metal_dispatch_profile(False, gate_width=True)
    expected = 24 if precision != "fp32" and kv == "fp32" else 0
    if (
        after["tensor_swiglu128"] != before["tensor_swiglu128"]
        or after["tensor_swiglu"] - before["tensor_swiglu"] != expected
    ):
        raise AssertionError("one-page gate accounting")
    if not engine.cancel(key) or engine.stats()["reserved"] != 128:
        raise AssertionError("private page retained")


def main(path):
    prefix = " hello" * 128
    precision = os.environ["SLIE_METAL_COMPUTE"]
    for kv in ("fp32", "int4"):
        with Engine(
            path,
            backend="metal",
            slots=2048,
            concurrency=2,
            public_prefix=prefix,
            kv_format=kv,
        ) as engine:
            if capture(engine, prefix, 4, precision, kv) != capture(
                engine, prefix, 8, precision, kv
            ):
                raise AssertionError("wider paged prefill changed watched scores")
            check_counters(engine, prefix, precision, kv)


if __name__ == "__main__":
    main(sys.argv[1])
