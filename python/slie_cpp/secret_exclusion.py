"""Local conservative veto for authorized public lessons only. Never log matches."""

import re

# Bounded literals and delimiters. No evaluation, remote validation or content logs.
_MARKERS = re.compile(
    rb"-----BEGIN (?:[A-Z0-9 ]{1,32} )?PRIVATE KEY-----"
    rb"|\bbearer\s{1,16}[A-Za-z0-9_./+=~-]{8,}"
    rb"|\b(?:gh[pousr]_|github_pat_|sk-|xox[baprs]-)[A-Za-z0-9_-]{16,}"
    rb"|\b(?:AKIA|ASIA)[A-Z0-9]{16}\b"
    rb"|[a-z][a-z0-9+.-]{0,20}://[^\s/:@]{1,128}:[^\s/@]{1,256}@"
    rb"|(?:password|passwd|pwd|api[_-]?key|client[_-]?secret|access[_-]?token|"
    rb"auth[_-]?token|refresh[_-]?token|secret[_-]?key|authorization|secret|\btoken)"
    rb"""["']?\s{0,64}(?:=(?!=)|:)\s{0,64}["']?[^\s"'=]""",
    re.IGNORECASE,
)


def excluded(prompt, continuation=b""):
    return excluded_bytes(prompt.encode(), continuation)


def excluded_bytes(prompt, continuation):
    # A token boundary can fall inside a UTF-8 character.
    if any(
        type(part) is not bytes or len(part) > 65536 for part in (prompt, continuation)
    ):
        return True
    raw = prompt + continuation
    return (
        len(raw) > 131072
        or b"\0" in raw
        or _MARKERS.search(prompt) is not None
        or _MARKERS.search(raw) is not None
        or _MARKERS.search(continuation) is not None
    )


def screen_repair(engine, ids, first):
    """Check each side and their concatenation, without revealing decoded content."""
    try:
        prompt = engine.repair_bytes(ids[:first])
        target = engine.repair_bytes(ids[first:])
    except Exception:  # noqa: BLE001 - never expose decoder exception content
        raise PermissionError("repair decoding unavailable") from None
    if excluded_bytes(prompt, target) or not prompt or not target:
        raise PermissionError("public lesson excluded")
