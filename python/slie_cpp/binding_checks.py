"""Private first-line checks for trusted decimal assignment tasks."""
import re


def checked_binding(assignments, key, completion, *, trusted=False):
    """Validate a return suffix for a host-specified name and assignment block.

    The host guarantees that this block defines the requested value at return.
    No inference of intent from comments, no evaluation of generated code.
    Only the returned bytes are checked. None means use the parent.
    """
    if (trusted is not True or type(assignments) is not bytes or
            not 1 <= len(assignments) <= 4096 or not assignments.endswith(b"\n") or
            type(key) is not bytes or not 1 <= len(key) <= 128 or
            type(completion) is not bytes or len(completion) > 4096):
        return None
    bindings = {}
    for row in assignments[:-1].split(b"\n"):
        match = re.fullmatch(rb"([A-Z][A-Z_0-9]{0,127}) = (0|[1-9][0-9]{0,17})", row)
        if not match or match[1] in bindings:
            return None
        bindings[match[1]] = match[2]
    line, sep, _ = completion.partition(b"\n")
    if (not sep or not line.startswith((b" ", b"\t")) or
            line.strip(b" \t") != bindings.get(key)):
        return None
    return line + sep
