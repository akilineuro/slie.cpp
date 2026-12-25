"""Fixed-size ordered provenance for approved public sensitivity-profile inputs."""

import hashlib
import struct
import zipfile

_TAG = b"slie-public-profile-v1:"


def initial(checkpoint):
    return hashlib.sha256(_TAG + bytes.fromhex(checkpoint)).digest()


def advance(state, tokens):
    if not tokens or any(type(t) is not int or not 0 <= t < 2**32 for t in tokens):
        raise ValueError("invalid public profile input")
    row = struct.pack(f"<{1 + len(tokens)}I", len(tokens), *tokens)
    return hashlib.sha256(state + row).digest()


def binding(state, count):
    return _TAG + f"{count:016x}:".encode() + state.hex().encode()


def read_state(path, count):
    """Restore only recognized complete input records for streaming extension."""
    with zipfile.ZipFile(path) as archive:
        comment = archive.comment
    if not comment.startswith(_TAG):
        return None
    if len(comment) != len(_TAG) + 81:
        raise ValueError("invalid profile input record")
    state = bytes.fromhex(comment[-64:].decode("ascii"))
    if comment != binding(state, count):
        raise ValueError("profile input count mismatch")
    return state


def verify_inputs(path, checkpoint, prefixes):
    state = initial(checkpoint)
    for tokens in prefixes:
        state = advance(state, tokens)
    try:
        with zipfile.ZipFile(path) as archive:
            if archive.comment != binding(state, len(prefixes)):
                raise PermissionError("profile inputs absent or inconsistent")
    except zipfile.BadZipFile:
        raise PermissionError("invalid planning profile") from None
