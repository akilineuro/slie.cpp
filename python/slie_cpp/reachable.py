"""Single-token arithmetic supervision from verified first-line traces."""
from .arithmetic_check import grade


def decision(task, generated, alternatives, pieces):
    """Return (offset, target) for the longest matching verified continuation."""
    def decode(tokens):
        if not 1 <= len(tokens) <= 32 or any(type(t) is not int or t < 0 for t in tokens):
            raise ValueError("invalid tokens")
        chunks = [pieces[t] for t in tokens]
        if any(type(p) is not bytes or not p for p in chunks) or b"\n" in b"".join(chunks[:-1]):
            raise ValueError("invalid first line")
        return b"".join(chunks)

    raw = decode(generated)
    first, sep, _ = raw.partition(b"\n")
    if grade(first+sep,*task) != "wrong":
        return None
    choices = []
    for candidate in alternatives:
        if grade(decode(candidate),*task) != "pass":
            raise ValueError("unverified alternative")
        for offset,(actual,target) in enumerate(zip(generated,candidate)):
            if actual == target:
                continue
            # A missing operator before a premature newline is substantive.
            if pieces[target].strip() and pieces[target].strip()!=pieces[actual].strip():
                choices.append((offset,target))
            break
    return max(choices,key=lambda item:item[0],default=None)
