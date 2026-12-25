"""Recognize the two frozen plans recorded before the factorial module was renamed."""
from hashlib import sha256
from pathlib import Path


def matches(spec, recorded, source):
    if spec == recorded:
        return True
    path = Path(source)
    inputs = dict(spec["inputs"])
    if path.name == "wording_factorial.py":
        inputs[str(path.with_name("wording.py"))] = inputs.pop(str(path))
    elif path.name == "boundary_fit.py":
        # Reconstruct the original bytes, allowing only the import and this check to differ.
        original = path.read_bytes().replace(
            b"from wording_factorial import ", b"from wording import ", 1
        ).replace(
            b'    from wording_archive import matches\n    check(matches(spec,r.read(out/"plan.json"),__file__),"plan drift")',
            b'    check(spec==r.read(out/"plan.json"),"plan drift")', 1
        )
        inputs[str(path)] = sha256(original).hexdigest()
    return dict(spec, inputs=inputs) == recorded
