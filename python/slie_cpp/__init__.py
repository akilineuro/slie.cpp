"""Local SLIE.cpp bindings. One Engine owns a model and its request queue."""
import ctypes as c
import os
import sys
from dataclasses import dataclass, field
from pathlib import Path
from threading import Lock

_u, _n, _p, _s = c.c_uint64, c.c_uint32, c.c_void_p, c.c_char_p


def _checkpoint_stamp(path):
    try:
        info = os.stat(path)
    except OSError:
        return None
    return info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns


class _Event(c.Structure):
    _fields_ = [("id", _u), ("piece", _p), ("bytes", c.c_size_t), ("token", _n),
                ("prompt_tokens", _n), ("generated", _n), ("finish", _n)]


class _Timing(c.Structure):
    _fields_ = [("queue_ns", _u), ("active_ns", _u)]


class _Progress(c.Structure):
    _fields_ = [("id", _u), ("processed", _u)]


class _Cancellations(c.Structure):
    _fields_ = [(name, _u) for name in (
        "cancelled_queued cancelled_prefill cancelled_decode "
        "cancelled_prompt_tokens cancelled_generated_tokens").split()]


class _Stats(c.Structure):
    _fields_ = [(name, _u) for name in (
        "active queued reserved capacity resident hits bytes_per_token batches "
        "processed peak_batch peak_active").split()]


@dataclass(frozen=True)
class Event:
    id: int
    piece: bytes
    token: int
    prompt_tokens: int
    generated: int
    finish: str | None
    cached_tokens: int | None = None
    queue_ns: int | None = field(default=None, compare=False, repr=False)
    active_ns: int | None = field(default=None, compare=False, repr=False)
    logits: tuple[float, ...] = field(default=(), compare=False, repr=False)


def _library():
    name = {"darwin": "libslie_engine.dylib", "win32": "slie_engine.dll"}.get(
        sys.platform, "libslie_engine.so")
    path = Path(__file__).resolve().parents[2] / "build" / name
    lib = c.CDLL(os.environ.get("SLIE_LIBRARY", str(path)))
    for fn, result, params in [
        (lib.slie_open_metal, _p, [_s, _u, _u, _n, _n, _s, c.c_size_t]),
        (lib.slie_open_kv, _p, [_s, _u, _u, _n, _n, c.c_int, _s, c.c_size_t, _s]),
        (lib.slie_close, None, [_p]), (lib.slie_error, _s, []),
        (lib.slie_submit_version, _u, [_p, _u, _s, c.c_size_t, _n, c.c_double, _u, c.c_int]),
        (lib.slie_stage, _u, [_p, _s, _s, _s]), (lib.slie_retire, c.c_int, [_p, _u]),
        (lib.slie_tick, c.c_int, [_p, c.POINTER(_Event), c.c_size_t]),
        (lib.slie_cancel, c.c_int, [_p, _u]), (lib.slie_get_stats, _Stats, [_p]),
    ]:
        fn.argtypes, fn.restype = params, result
    if hasattr(lib,"slie_stage_gated_down"):
        lib.slie_stage_gated_down.argtypes = [_p, _s, _s, _s, c.POINTER(c.c_float), c.POINTER(c.c_float), _n]
        lib.slie_stage_gated_down.restype = _u
    if hasattr(lib,"slie_stage_final_down"):
        lib.slie_stage_final_down.argtypes = [_p, _s, _s, _s]
        lib.slie_stage_final_down.restype = _u
    if hasattr(lib,"slie_get_prompt_progress"):
        lib.slie_get_prompt_progress.argtypes = [_p, c.POINTER(_Progress), c.c_size_t]
        lib.slie_get_prompt_progress.restype = c.c_int
    if hasattr(lib,"slie_get_stats_detailed"):
        lib.slie_get_stats_detailed.argtypes = [_p,c.POINTER(_u),c.POINTER(_Cancellations)]
        lib.slie_get_stats_detailed.restype = _Stats
    if hasattr(lib,"slie_get_stats_prefill"):
        lib.slie_get_stats_prefill.argtypes = [_p, c.POINTER(_u)]
        lib.slie_get_stats_prefill.restype = _Stats
    if hasattr(lib,"slie_metal_command_detail"):
        lib.slie_metal_command_detail.argtypes = [_p,c.c_int,c.POINTER(_u)]
        lib.slie_metal_command_detail.restype = c.c_int
    if hasattr(lib,"slie_metal_dispatch_profile"):
        lib.slie_metal_dispatch_profile.argtypes = [_p,c.c_int,c.POINTER(_u)]
        lib.slie_metal_dispatch_profile.restype = c.c_int
    if hasattr(lib,"slie_metal_dispatch_profile_v2"):
        lib.slie_metal_dispatch_profile_v2.argtypes = [_p,c.c_int,c.POINTER(_u)]
        lib.slie_metal_dispatch_profile_v2.restype = c.c_int
    if hasattr(lib,"slie_metal_command_times"):
        lib.slie_metal_command_times.argtypes = [_p,c.c_int,c.POINTER(_u)]
        lib.slie_metal_command_times.restype = c.c_int
    if hasattr(lib,"slie_metal_profile"):
        lib.slie_metal_profile.argtypes = [_p,c.c_int,*([c.POINTER(_u)]*3)]
        lib.slie_metal_profile.restype = c.c_int
    if hasattr(lib, "slie_frozen_only"):
        lib.slie_frozen_only.argtypes = [_p]
        lib.slie_frozen_only.restype = c.c_int
    if hasattr(lib,"slie_replica"):
        lib.slie_replica.argtypes = [_p]
        lib.slie_replica.restype = _p
        lib.slie_shares_model.argtypes = [_p,_p]
        lib.slie_shares_model.restype = c.c_int
    if hasattr(lib, "slie_shared_public_tokens"):
        lib.slie_shared_public_tokens.argtypes = [_p,_p]
        lib.slie_shared_public_tokens.restype = _n
    if hasattr(lib, "slie_open_cpu_snapshot"):
        lib.slie_open_cpu_snapshot.argtypes = [*lib.slie_open_kv.argtypes, c.c_int, _s, c.POINTER(c.c_int)]
        lib.slie_open_cpu_snapshot.restype = _p
    if hasattr(lib, "slie_open_metal_snapshot"):
        lib.slie_open_metal_snapshot.argtypes = [*lib.slie_open_metal.argtypes, _s, c.c_int, _s, c.POINTER(c.c_int)]
        lib.slie_open_metal_snapshot.restype = _p
    if hasattr(lib, "slie_open_special"):
        lib.slie_open_special.argtypes = [_s, _u, _u, _n, _n, c.c_int, _s, c.c_size_t, _s, _s]
        lib.slie_open_special.restype = _p
    if hasattr(lib, "slie_retry_prompt"):
        lib.slie_retry_prompt.argtypes = [_p, _u, _u]
        lib.slie_retry_prompt.restype = c.c_int
    if hasattr(lib, "slie_retry_metal"):
        lib.slie_retry_metal.argtypes = [_p, _u, _u]
        lib.slie_retry_metal.restype = c.c_int
    if hasattr(lib, "slie_tick_cached"):
        lib.slie_tick_cached.argtypes = [_p, c.POINTER(_Event), c.c_size_t, c.POINTER(_n)]
        lib.slie_tick_cached.restype = c.c_int
    if hasattr(lib, "slie_tick_scores"):
        lib.slie_tick_scores.argtypes = [*lib.slie_tick_cached.argtypes, c.POINTER(_Timing),
                                        c.POINTER(_n), c.c_size_t, c.POINTER(c.c_float), c.c_size_t]
        lib.slie_tick_scores.restype = c.c_int
        if hasattr(lib, "slie_tick_logprobs"):
            lib.slie_tick_logprobs.argtypes = lib.slie_tick_scores.argtypes
            lib.slie_tick_logprobs.restype = c.c_int
    if hasattr(lib, "slie_tick_timed"):
        lib.slie_tick_timed.argtypes = [*lib.slie_tick_cached.argtypes, c.POINTER(_Timing)]
        lib.slie_tick_timed.restype = c.c_int
    if hasattr(lib, "slie_set_last_slot_min"):
        lib.slie_set_last_slot_min.argtypes = [_p, _n]
        lib.slie_set_last_slot_min.restype = c.c_int
    if hasattr(lib, "slie_set_pending_limit"):
        lib.slie_set_pending_limit.argtypes = [_p, _u]
        lib.slie_set_pending_limit.restype = c.c_int
    if hasattr(lib, "slie_set_prompt_lead_us"):
        lib.slie_set_prompt_lead_us.argtypes = [_p, _n]
        lib.slie_set_prompt_lead_us.restype = c.c_int
    if hasattr(lib, "slie_set_max_bypasses"):
        lib.slie_set_max_bypasses.argtypes = [_p, _n]
        lib.slie_set_max_bypasses.restype = c.c_int
    if hasattr(lib, "slie_repair_bytes"):
        lib.slie_repair_bytes.argtypes = [_p, c.POINTER(_n), c.c_size_t, _p, c.c_size_t]
        lib.slie_repair_bytes.restype = c.c_int
    if hasattr(lib, "slie_answer_bytes"):
        lib.slie_answer_bytes.argtypes = [_p, c.POINTER(_n), c.c_size_t, _p, c.c_size_t]
        lib.slie_answer_bytes.restype = c.c_int
    if hasattr(lib, "slie_prompt_matches"):
        lib.slie_prompt_matches.argtypes = [_p, _s, c.c_size_t, c.POINTER(_n), c.c_size_t]
        lib.slie_prompt_matches.restype = c.c_int
    if hasattr(lib, "slie_add_metal_prefix"):
        lib.slie_add_metal_prefix.argtypes = [_p, _s, c.c_size_t]
        lib.slie_add_metal_prefix.restype = c.c_int
    if hasattr(lib, "slie_set_metal_backfill"):
        lib.slie_set_metal_backfill.argtypes = [_p, c.c_int]
        lib.slie_set_metal_backfill.restype = c.c_int
    if hasattr(lib, "slie_set_metal_adaptive_prefill"):
        lib.slie_set_metal_adaptive_prefill.argtypes = [_p, c.c_int]
        lib.slie_set_metal_adaptive_prefill.restype = c.c_int
    if hasattr(lib, "slie_set_metal_tiled_prompts"):
        lib.slie_set_metal_tiled_prompts.argtypes = [_p, c.c_int]
        lib.slie_set_metal_tiled_prompts.restype = c.c_int
    if hasattr(lib, "slie_set_metal_join_pages"):
        lib.slie_set_metal_join_pages.argtypes = [_p, c.c_int]
        lib.slie_set_metal_join_pages.restype = c.c_int
    if hasattr(lib, "slie_set_metal_prefill_pages"):
        lib.slie_set_metal_prefill_pages.argtypes = [_p, _n]
        lib.slie_set_metal_prefill_pages.restype = c.c_int
    if hasattr(lib, "slie_set_prefill_budget"):
        lib.slie_set_prefill_budget.argtypes = [_p, _n]
        lib.slie_set_prefill_budget.restype = c.c_int
    if hasattr(lib, "slie_set_prefer_short_prompts"):
        lib.slie_set_prefer_short_prompts.argtypes = [_p, c.c_int]
        lib.slie_set_prefer_short_prompts.restype = c.c_int
    if hasattr(lib, "slie_set_mixed_target"):
        lib.slie_set_mixed_target.argtypes = [_p, _n]
        lib.slie_set_mixed_target.restype = c.c_int
    if hasattr(lib, "slie_set_decode_reserve"):
        lib.slie_set_decode_reserve.argtypes = [_p, _n]
        lib.slie_set_decode_reserve.restype = c.c_int
    if hasattr(lib, "slie_set_decode_prefill_budget"):
        lib.slie_set_decode_prefill_budget.argtypes = [_p, _n]
        lib.slie_set_decode_prefill_budget.restype = c.c_int
    if hasattr(lib, "slie_open_discrete"):
        lib.slie_open_discrete.argtypes = [*lib.slie_open_metal.argtypes, _s]
        lib.slie_open_discrete.restype = _p
        if hasattr(lib, "slie_open_discrete_kv"):
            lib.slie_open_discrete_kv.argtypes = [*lib.slie_open_discrete.argtypes, _s]
            lib.slie_open_discrete_kv.restype = _p
    if hasattr(lib, "slie_open_metal_kv"):
        lib.slie_open_metal_kv.argtypes = [*lib.slie_open_metal.argtypes, _s]
        lib.slie_open_metal_kv.restype = _p
    return lib


def _uint(value, bits=64):
    if type(value) is not int or not 0 <= value < (1 << bits):
        raise ValueError(f"expected unsigned {bits}-bit integer")
    return value


class BusyError(RuntimeError):
    pass


class Engine:
    # Synthetic benchmark only. Record the return from ctypes before event conversion.
    _tick_return_clock = None

    def __init__(self, path, *, slots=1_000_000, kv_bytes=1 << 30, concurrency=32,
                 queue_limit=128, q8=None, public_prefix="", kv_format="fp32", backend="cpu",
                 prefill_budget=0, decode_prefill_budget=0, decode_reserve=0, mixed_target=0, prefer_short_prompts=False,
                 public_prefix_special=False, public_snapshot=None,
                 max_bypasses=0, metal_prefill_pages=None, metal_join_pages=False, metal_tiled_prompts=False, metal_backfill=False, metal_adaptive_prefill=False, prompt_lead_us=0, pending_limit=0, last_slot_min=0):
        self._lock = Lock()
        self._stage_lock = Lock()
        self._lib = _library()
        prefix = public_prefix.encode()
        path = os.fsencode(path)
        if b"\0" in path:
            raise ValueError("invalid model path")
        if kv_format == "fp16" and backend != "cuda":
            raise ValueError("FP16 KV requires CUDA")
        if kv_format not in ("fp32", "fp16", "bf16", "int8", "int4", "fp8_e4m3fn"):
            raise ValueError("unknown KV format")
        self._checkpoint_path = os.path.abspath(path)
        self._checkpoint_stamp = _checkpoint_stamp(self._checkpoint_path)
        args = path, _uint(slots), _uint(kv_bytes), _uint(concurrency, 32), _uint(queue_limit, 32)
        _uint(pending_limit)
        _uint(last_slot_min,32)
        if _uint(prompt_lead_us,32) and not _uint(max_bypasses,32):
            raise ValueError("prompt_lead_us requires positive max_bypasses")
        if type(prefer_short_prompts) is not bool or (prefer_short_prompts and backend!="cpu"):
            raise ValueError("prefer_short_prompts must be boolean and requires CPU when enabled")
        if type(metal_backfill) is not bool or (metal_backfill and backend!="metal"):
            raise ValueError("metal_backfill must be boolean and requires Metal when enabled")
        if type(metal_adaptive_prefill) is not bool or (metal_adaptive_prefill and backend!="metal"):
            raise ValueError("metal_adaptive_prefill must be boolean and requires Metal when enabled")
        if type(metal_tiled_prompts) is not bool or (metal_tiled_prompts and backend!="metal"):
            raise ValueError("metal_tiled_prompts must be boolean and requires Metal when enabled")
        if type(metal_join_pages) is not bool or (metal_join_pages and backend!="metal"):
            raise ValueError("metal_join_pages must be boolean and requires Metal when enabled")
        if type(public_prefix_special) is not bool:
            raise ValueError("public_prefix_special must be boolean")
        self.snapshot_restored = None
        if public_snapshot is not None:
            snapshot = os.fsencode(public_snapshot)
            if backend not in ("cpu", "metal") or not prefix or not snapshot or b"\0" in snapshot:
                raise ValueError("public snapshots require CPU or Metal, a public prefix and a valid path")
            if backend == "metal" and q8:
                raise ValueError("Metal requires the CPU Q8 activation option to be off")
            opener = getattr(self._lib, f"slie_open_{backend}_snapshot", None)
            if opener is None:
                raise ValueError("Rebuild slie_engine for public KV snapshots")
            restored = c.c_int()
            if backend == "cpu":
                args += (-1 if q8 is None else bool(q8),)
            self._handle = opener(*args, prefix, len(prefix), kv_format.encode(), public_prefix_special,
                                  snapshot, c.byref(restored))
            self.snapshot_restored = bool(restored.value)
        elif public_prefix_special:
            if backend not in ("cpu", "metal", "cuda", "hip", "host-check"):
                raise ValueError("unknown inference backend")
            if not hasattr(self._lib, "slie_open_special"):
                raise ValueError("Rebuild slie_engine for special-token prefixes")
            self._handle = self._lib.slie_open_special(
                *args, backend == "cpu" if q8 is None else bool(q8),
                prefix, len(prefix), kv_format.encode(), backend.encode())
        elif backend == "metal":
            if q8:
                raise ValueError("Metal requires the CPU Q8 activation option to be off")
            if kv_format == "fp32":
                self._handle = self._lib.slie_open_metal(*args, prefix, len(prefix))
            elif hasattr(self._lib, "slie_open_metal_kv"):
                self._handle = self._lib.slie_open_metal_kv(*args, prefix, len(prefix), kv_format.encode())
            else:
                raise ValueError("Rebuild slie_engine for Metal cache format selection")
        elif backend in ("cuda", "hip", "host-check"):
            if q8 or (backend != "cuda" and kv_format != "fp32"):
                raise ValueError("unsupported discrete activation or KV format")
            if not hasattr(self._lib,"slie_open_discrete"):
                raise ValueError("Rebuild slie_engine for discrete GPU inference")
            if kv_format == "fp32":
                self._handle = self._lib.slie_open_discrete(*args,prefix,len(prefix),backend.encode())
            elif hasattr(self._lib, "slie_open_discrete_kv"):
                self._handle = self._lib.slie_open_discrete_kv(
                    *args, prefix, len(prefix), backend.encode(), kv_format.encode())
            else:
                raise ValueError("Rebuild slie_engine for 16-bit CUDA KV")
        elif backend == "cpu":
            self._handle = self._lib.slie_open_kv(
                *args, -1 if q8 is None else bool(q8), prefix, len(prefix), kv_format.encode())
        else:
            raise ValueError("unknown inference backend")
        if not self._handle:
            raise ValueError(self._error())
        self._buffers(concurrency)
        if metal_backfill:
            self.set_metal_backfill(True)
        if metal_adaptive_prefill:
            self.set_metal_adaptive_prefill(True)
        if metal_tiled_prompts:
            self.set_metal_tiled_prompts(True)
        if metal_join_pages:
            self.set_metal_join_pages(True)
        if metal_prefill_pages is not None:
            self.set_metal_prefill_pages(metal_prefill_pages)
        if pending_limit:
            self.set_pending_limit(pending_limit)
        if last_slot_min:
            self.set_last_slot_min(last_slot_min)
        if _uint(max_bypasses,32):
            self.set_max_bypasses(max_bypasses)
        if _uint(prompt_lead_us,32):
            self.set_prompt_lead_us(prompt_lead_us)
        if _uint(prefill_budget,32):
            self.set_prefill_budget(prefill_budget)
        if prefer_short_prompts:
            self.set_prefer_short_prompts(True)
        if _uint(mixed_target,32):
            self.set_mixed_target(mixed_target)
        if _uint(decode_reserve,32):
            self.set_decode_reserve(decode_reserve)
        if _uint(decode_prefill_budget,32):
            self.set_decode_prefill_budget(decode_prefill_budget)

    @property
    def frozen_only(self):
        """True when the validated model path supports only plain, frozen generation."""
        return self._frozen_only

    def _buffers(self, concurrency):
        self._frozen_only = (hasattr(self._lib, "slie_frozen_only")
                             and self._lib.slie_frozen_only(self._handle) == 1)
        concurrency = min(concurrency, 64)
        self._events = (_Event * concurrency)()
        self._cached = (_n * concurrency)() if hasattr(self._lib, "slie_tick_cached") else None
        self._timing = (_Timing * concurrency)() if hasattr(self._lib, "slie_tick_timed") else None

    def replica(self):
        """New base worker with the same immutable weights and a private KV pool."""
        if not hasattr(self._lib,"slie_replica"):
            raise RuntimeError("Rebuild slie_engine for shared model replicas")
        worker = Engine.__new__(Engine)
        worker._lock = Lock()
        worker._stage_lock = Lock()
        worker._lib = self._lib
        worker._checkpoint_path = self._checkpoint_path
        worker._checkpoint_stamp = self._checkpoint_stamp
        worker.snapshot_restored = None
        # close() acquires this lock first. Ordinary ticks can continue while
        # the replica prepares its prefix and creates its workspace.
        with self._stage_lock:
            worker._handle = self._lib.slie_replica(self._ptr)
        if not worker._handle:
            raise RuntimeError(self._error())
        worker._buffers(len(self._events))
        return worker

    def model_layout(self):
        """Read immutable tensor descriptors from the same GGUF mapping used by inference."""
        from .layout import read_layout
        with self._lock:
            return read_layout(self._lib, self._ptr)

    def shares_model(self, other):
        """Whether both live workers retain the same native backbone."""
        if not isinstance(other,Engine):
            raise TypeError("expected Engine")
        if not hasattr(self._lib,"slie_shares_model"):
            raise RuntimeError("Rebuild slie_engine for shared model replicas")
        if self is other:
            with self._lock:
                return bool(self._ptr)
        first, second = sorted((self,other),key=id)
        with first._lock, second._lock:
            a,b = self._ptr,other._ptr
            return (self._lib._handle == other._lib._handle and
                    bool(self._lib.slie_shares_model(a,b)))

    def shared_public_tokens(self, other):
        """Number of pinned CPU tokens backed by the same physical pages."""
        if not isinstance(other, Engine):
            raise TypeError("expected Engine")
        if not hasattr(self._lib, "slie_shared_public_tokens"):
            raise RuntimeError("Rebuild slie_engine for public page sharing")
        if self is other:
            with self._lock:
                return self._lib.slie_shared_public_tokens(self._ptr, self._ptr)
        first, second = sorted((self, other), key=id)
        with first._lock, second._lock:
            if self._lib._handle != other._lib._handle:
                return 0
            return self._lib.slie_shared_public_tokens(self._ptr, other._ptr)

    def set_last_slot_min(self, minimum):
        """Reserve the final queue slot for longer uncached prompts while idle."""
        with self._lock:
            if not hasattr(self._lib,"slie_set_last_slot_min"):
                raise ValueError("Rebuild slie_engine for last slot reservation")
            if self._lib.slie_set_last_slot_min(self._ptr,_uint(minimum,32)):
                raise ValueError(self._error())

    def set_pending_limit(self, limit):
        """While idle, cap pending private prompt tokens. Zero disables the cap."""
        with self._lock:
            if not hasattr(self._lib, "slie_set_pending_limit"):
                raise ValueError("Rebuild slie_engine for pending token limits")
            if self._lib.slie_set_pending_limit(self._ptr, _uint(limit)):
                raise ValueError(self._error())

    def set_max_bypasses(self, limit):
        """While idle, bound later admissions past each waiting request."""
        with self._lock:
            if not hasattr(self._lib,"slie_set_max_bypasses"):
                raise ValueError("Rebuild slie_engine for bounded backfill")
            if self._lib.slie_set_max_bypasses(self._ptr,_uint(limit,32)):
                raise ValueError(self._error())

    def set_prompt_lead_us(self, lead):
        """Prioritize additional uncached prompt pages under active-slot pressure."""
        with self._lock:
            if not hasattr(self._lib,"slie_set_prompt_lead_us"):
                raise ValueError("Rebuild slie_engine for prompt lead scheduling")
            if self._lib.slie_set_prompt_lead_us(self._ptr,_uint(lead,32)):
                raise ValueError(self._error())

    def answer_bytes(self, ids):
        """Decode a bounded canonical continuation on this engine for local screening."""
        return self._screen_bytes(ids, "slie_answer_bytes", 256)

    def repair_bytes(self, ids):
        """Decode one side of a trusted repair, preserving token bytes."""
        return self._screen_bytes(ids, "slie_repair_bytes", 32768)

    def _screen_bytes(self, ids, symbol, limit):
        if not 1 <= len(ids) <= limit or any(type(i) is not int or not 0 <= i < 2**32 for i in ids):
            raise ValueError("invalid answer tokens")
        tokens = (_n * len(ids))(*ids)
        out = c.create_string_buffer(65536)
        with self._lock:
            decode = getattr(self._lib, symbol, None)
            if decode is None:
                raise RuntimeError("rebuild slie_engine for lesson screening")
            n = decode(self._ptr, tokens, len(ids), out, len(out))
            if n < 0:
                raise ValueError("invalid canonical answer")
            return out.raw[:n]

    def prompt_matches(self, text, ids):
        """Compare approved IDs with ordinary prompt tokenization on this engine."""
        if type(text) is not str or not text or not ids or any(
            type(i) is not int or not 0 <= i < 2**32 for i in ids
        ):
            raise ValueError("expected a prompt and unsigned token IDs")
        data = text.encode()
        tokens = (_n * len(ids))(*ids)
        with self._lock:
            if not hasattr(self._lib, "slie_prompt_matches"):
                raise RuntimeError("rebuild slie_engine for adapter prompt validation")
            result = self._lib.slie_prompt_matches(self._ptr, data, len(data), tokens, len(ids))
            if result < 0:
                raise ValueError(self._error())
            return result == 1

    def add_metal_prefix(self, text):
        """Pin public text with 1..63 tokens beyond any shared pages. Include the entire prefix."""
        if type(text) is not str:
            raise ValueError("expected public text")
        data = text.encode()
        with self._lock:
            if not hasattr(self._lib,"slie_add_metal_prefix"):
                raise ValueError("Rebuild slie_engine for short Metal prefixes")
            n = self._lib.slie_add_metal_prefix(self._ptr,data,len(data))
            if n<0:
                raise ValueError(self._error())
            return n

    def set_metal_backfill(self, enabled):
        """Use remaining Metal prompt budget for later chunks that fit."""
        if type(enabled) is not bool:
            raise ValueError("expected boolean prompt backfill flag")
        with self._lock:
            if not hasattr(self._lib,"slie_set_metal_backfill"):
                raise ValueError("Rebuild slie_engine for Metal prompt backfill")
            if self._lib.slie_set_metal_backfill(self._ptr,enabled):
                raise ValueError(self._error())

    def set_metal_adaptive_prefill(self, enabled):
        """Allow a second prompt chunk for long inputs during decode."""
        if type(enabled) is not bool:
            raise ValueError("expected boolean adaptive prefill flag")
        with self._lock:
            if not hasattr(self._lib,"slie_set_metal_adaptive_prefill"):
                raise ValueError("Rebuild slie_engine for Metal adaptive prefill")
            if self._lib.slie_set_metal_adaptive_prefill(self._ptr,enabled):
                raise ValueError(self._error())

    def set_metal_tiled_prompts(self, enabled):
        """Opt into faster short prompt batches while idle. Scores can change."""
        if type(enabled) is not bool:
            raise ValueError("expected boolean prompt tiling flag")
        with self._lock:
            if not hasattr(self._lib,"slie_set_metal_tiled_prompts"):
                raise ValueError("Rebuild slie_engine for Metal prompt tiling")
            if self._lib.slie_set_metal_tiled_prompts(self._ptr,enabled):
                raise ValueError(self._error())

    def set_metal_join_pages(self, enabled):
        """Allow greedy tiled prompts to share intermediate page work while idle."""
        if type(enabled) is not bool:
            raise ValueError("expected boolean page joining flag")
        with self._lock:
            if not hasattr(self._lib,"slie_set_metal_join_pages"):
                raise ValueError("Rebuild slie_engine for Metal page joining")
            if self._lib.slie_set_metal_join_pages(self._ptr,enabled):
                raise ValueError(self._error())

    def set_metal_prefill_pages(self, pages):
        """Set 1..4 or 8 Metal pages. Only lone intermediate chunks can exceed four."""
        with self._lock:
            if not hasattr(self._lib,"slie_set_metal_prefill_pages"):
                raise ValueError("Rebuild slie_engine for multi-page Metal prefill")
            if self._lib.slie_set_metal_prefill_pages(self._ptr,_uint(pages,32)):
                raise ValueError(self._error())

    def set_prefill_budget(self, positions):
        """Limit private prefill work per tick while idle. Zero restores defaults."""
        with self._lock:
            if not hasattr(self._lib,"slie_set_prefill_budget"):
                raise ValueError("Rebuild slie_engine for prefill budgets")
            if self._lib.slie_set_prefill_budget(self._ptr,_uint(positions,32)):
                raise ValueError(self._error())

    def set_prefer_short_prompts(self, enabled):
        """While idle, let CPU prompt batches return early for short requests."""
        if type(enabled) is not bool:
            raise ValueError("expected boolean short prompt preference")
        with self._lock:
            if not hasattr(self._lib,"slie_set_prefer_short_prompts"):
                raise ValueError("Rebuild slie_engine for short prompt scheduling")
            if self._lib.slie_set_prefer_short_prompts(self._ptr,enabled):
                raise ValueError(self._error())

    def set_mixed_target(self, positions):
        """Set an idle CPU worker's combined mixed batch target (2..64, zero disables)."""
        with self._lock:
            if not hasattr(self._lib,"slie_set_mixed_target"):
                raise ValueError("Rebuild slie_engine for CPU mixed batches")
            if self._lib.slie_set_mixed_target(self._ptr,_uint(positions,32)):
                raise ValueError(self._error())

    def set_decode_reserve(self, positions):
        """Protect 1..63 decode rows on wide CPU ticks. Set zero to disable while idle."""
        with self._lock:
            if not hasattr(self._lib,"slie_set_decode_reserve"):
                raise ValueError("Rebuild slie_engine for CPU decode reservation")
            if self._lib.slie_set_decode_reserve(self._ptr,_uint(positions,32)):
                raise ValueError(self._error())

    def set_decode_prefill_budget(self, positions):
        """While idle, set an additional prompt cap for ticks with active decode."""
        with self._lock:
            if not hasattr(self._lib,"slie_set_decode_prefill_budget"):
                raise ValueError("Rebuild slie_engine for decode-time prefill budgets")
            if self._lib.slie_set_decode_prefill_budget(self._ptr,_uint(positions,32)):
                raise ValueError(self._error())

    def _error(self):
        return self._lib.slie_error().decode(errors="replace")

    @property
    def _ptr(self):
        if not self._handle:
            raise RuntimeError("closed engine")
        return self._handle

    def close(self):
        with self._stage_lock, self._lock:
            if self._handle:
                self._lib.slie_close(self._handle)
                self._handle = None

    def __del__(self):
        if getattr(self, "_handle", None):
            self.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    def _stage(self, path, expected_id, parent, *, final_down=False, minimum=None, paired_maximum=None):
        # Native staging reserves memory under the scheduler mutex, then releases
        # it during checkpoint validation and warmup. Keep the handle alive.
        path = os.fsencode(path)
        if b"\0" in path or any(len(d) != 64 or set(d) - set("0123456789abcdef")
                                 for d in (expected_id, parent)):
            raise ValueError("invalid adapter path or digest")
        with self._stage_lock:
            if type(final_down) is not bool:
                raise ValueError("expected boolean adapter selector")
            if final_down and not hasattr(self._lib, "slie_stage_final_down"):
                raise RuntimeError("rebuild slie_engine for final FFN staging")
            stage = self._lib.slie_stage_final_down if final_down else self._lib.slie_stage
            extra = ()
            if minimum is not None or paired_maximum is not None:
                if not final_down or not isinstance(minimum,(list,tuple)) or not 1 <= len(minimum) <= 32 or any(
                        type(v) not in (float, int) for v in minimum):
                    raise ValueError("expected numeric final-down thresholds")
                if not hasattr(self._lib, "slie_stage_gated_down"):
                    raise RuntimeError("rebuild slie_engine for activation gates")
                stage = self._lib.slie_stage_gated_down
                upper = None
                if paired_maximum is not None:
                    if (not isinstance(paired_maximum,(list,tuple)) or len(paired_maximum)!=len(minimum)
                            or any(type(v) not in (float,int) for v in paired_maximum)):
                        raise ValueError("expected matching numeric upper bounds")
                    upper = (c.c_float * len(minimum))(*paired_maximum)
                extra = ((c.c_float * len(minimum))(*minimum), upper, len(minimum))
            version = stage(self._ptr, path, expected_id.encode(), parent.encode(), *extra)
            if not version:
                raise ValueError(self._error())
            return version

    def _retire(self, version):
        with self._lock:
            return bool(self._lib.slie_retire(self._ptr, _uint(version)))

    def submit(self, prompt, max_tokens=16, *, temperature=0, seed=42, special=False):
        return self._submit(0, prompt, max_tokens, temperature=temperature, seed=seed, special=special)

    def _submit(self, version, prompt, max_tokens=16, *, temperature=0, seed=42, special=False):
        if type(temperature) not in (float, int) or not 0 <= temperature <= sys.float_info.max:
            raise ValueError("invalid temperature")
        data = prompt.encode()
        with self._lock:
            key = self._lib.slie_submit_version(
                self._ptr, _uint(version), data, len(data), _uint(max_tokens, 32),
                temperature, _uint(seed), bool(special))
            if not key:
                message = self._error()
                if message in ("request queue full", "pending token budget full"):
                    raise BusyError(message)
                raise ValueError(message)
            return key

    def tick(self, *, watch=(), logprobs=False):
        """Event.logits holds watched raw scores or, with logprobs=True, natural log probabilities."""
        if not isinstance(watch,(tuple,list)) or len(watch)>32:
            raise ValueError("watch must be a list or tuple of up to 32 token IDs")
        count=len(watch)
        if count:
            ids=(_n*count)(*(_uint(t,32) for t in watch))
            if not hasattr(self._lib,"slie_tick_scores"):
                raise RuntimeError("rebuild slie_engine for token scores")
        with self._lock:
            args = (self._ptr, self._events, len(self._events))
            if count:
                scores=(c.c_float*(count*len(self._events)))()
                fn = self._lib.slie_tick_logprobs if logprobs else self._lib.slie_tick_scores
                n = fn(*args,self._cached,self._timing,ids,count,scores,len(scores))
            elif self._timing is not None:
                n = self._lib.slie_tick_timed(*args, self._cached, self._timing)
            elif self._cached is not None:
                n = self._lib.slie_tick_cached(*args, self._cached)
            else:
                n = self._lib.slie_tick(*args)
            if self._tick_return_clock is not None:
                self._tick_return_time = self._tick_return_clock()
            if n < 0:
                raise RuntimeError(self._error())
            return [Event(e.id, c.string_at(e.piece, e.bytes) if e.bytes else b"",
                          e.token, e.prompt_tokens, e.generated,
                          (None, "stop", "length")[e.finish],
                          None if self._cached is None else self._cached[i],
                          None if self._timing is None else self._timing[i].queue_ns,
                          None if self._timing is None else self._timing[i].active_ns,
                          tuple(scores[i*count:(i+1)*count]) if count else ())
                    for i, e in enumerate(self._events[:n])]

    def _retry_prompt(self, key, version):
        """Try in-place CPU or Metal reuse. Older builds may support only Metal."""
        if not hasattr(self._lib,"slie_retry_prompt"):
            return self._retry_metal(key,version)
        with self._lock:
            return bool(self._lib.slie_retry_prompt(self._ptr,_uint(key),_uint(version)))

    def _retry_metal(self, key, version):
        """Rewind an unfinished greedy base request in place if supported."""
        with self._lock:
            return (hasattr(self._lib,"slie_retry_metal") and
                    bool(self._lib.slie_retry_metal(self._ptr,_uint(key),_uint(version))))

    def cancel(self, key):
        with self._lock:
            return bool(self._lib.slie_cancel(self._ptr, _uint(key)))

    def metal_dispatch_profile(self, enabled, *, gate_width=False):
        """Toggle Metal profiling and read cumulative timing and kernel counts."""
        if type(enabled) is not bool:
            raise ValueError("expected boolean profiling flag")
        if type(gate_width) is not bool:
            raise ValueError("expected boolean gate_width")
        names = ("commands", "gpu_ns", "missing", "submit_ns", "wake_ns",
                 "invalid", "overlap", "outside", "tensor_linear", "tensor_swiglu",
                 "flash_tensor", "flash_packed", "flash", "causal")
        symbol = "slie_metal_dispatch_profile"
        if gate_width:
            names += ("tensor_swiglu128",)
            symbol += "_v2"
        with self._lock:
            read = getattr(self._lib, symbol, None)
            if read is None:
                raise RuntimeError("rebuild slie_engine for dispatch profiling")
            fields = (_u * len(names))()
            if read(self._ptr, enabled, fields):
                raise ValueError(self._error())
            return dict(zip(names, fields, strict=True))

    def metal_command_times(self, enabled, *, detail=False):
        """Profile totals plus submission ns, wake ns and invalid split count."""
        if type(enabled) is not bool:
            raise ValueError("expected boolean profiling flag")
        with self._lock:
            name = "slie_metal_command_detail" if detail else "slie_metal_command_times"
            if not hasattr(self._lib, name):
                raise RuntimeError("rebuild slie_engine for command timing")
            fields = (_u*(8 if detail else 6))()
            if getattr(self._lib,name)(self._ptr, enabled, fields):
                raise ValueError(self._error())
            return tuple(fields)

    def metal_profile(self, enabled):
        """Enable or disable timing, returning cumulative commands, GPU ns and missing timestamps."""
        if type(enabled) is not bool:
            raise ValueError("expected boolean profiling flag")
        with self._lock:
            if not hasattr(self._lib, "slie_metal_profile"):
                raise RuntimeError("rebuild slie_engine for Metal timing")
            fields = [_u() for _ in range(3)]
            if self._lib.slie_metal_profile(self._ptr, enabled, *(c.byref(v) for v in fields)):
                raise ValueError(self._error())
            return tuple(v.value for v in fields)

    def prompt_progress(self):
        """Map active, unfinished prompts to cumulative private positions processed."""
        if not hasattr(self._lib,"slie_get_prompt_progress"):
            raise RuntimeError("rebuild slie_engine for prompt progress")
        with self._lock:
            capacity = max(len(self._events), self._lib.slie_get_stats(self._ptr).active)
            out = (_Progress * capacity)()
            n = self._lib.slie_get_prompt_progress(self._ptr, out, len(out))
            if n < 0:
                raise RuntimeError(self._error())
            return {r.id:r.processed for r in out[:n]}

    def stats(self):
        with self._lock:
            extra = {}
            if hasattr(self._lib, "slie_get_stats_detailed"):
                pending, counts = _u(), _Cancellations()
                s = self._lib.slie_get_stats_detailed(self._ptr,c.byref(pending),c.byref(counts))
                extra = {k:getattr(counts,k) for k,_ in counts._fields_}
                extra["pending_prefill"] = pending.value
            elif hasattr(self._lib, "slie_get_stats_prefill"):
                pending = _u()
                s = self._lib.slie_get_stats_prefill(self._ptr, c.byref(pending))
                extra["pending_prefill"] = pending.value
            else:
                s = self._lib.slie_get_stats(self._ptr)
            return {**extra, **{name: getattr(s, name) for name, _ in s._fields_}}
