"""Trusted local adapter capacity settings for an idle engine."""
import ctypes


def set_adapter_slots(engine, slots):
    """Allow two (default) or three resident adapters, excluding base.

    Call before staging any versions. An extra adapter consumes additional
    memory. This option changes neither request concurrency nor the KV pool.
    """
    if type(slots) is not int or slots not in (2,3):
        raise ValueError("expected two or three adapter slots")
    with engine._stage_lock,engine._lock:
        fn = getattr(engine._lib,"slie_set_adapter_slots",None)
        if fn is None:
            raise RuntimeError("rebuild slie_engine for configurable adapter slots")
        fn.argtypes = [ctypes.c_void_p,ctypes.c_uint32]
        fn.restype = ctypes.c_int
        if fn(engine._ptr,slots):
            raise ValueError(engine._error())
