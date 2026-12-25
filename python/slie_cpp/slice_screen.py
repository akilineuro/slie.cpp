"""Finite examples for local candidate screening. A match is provisional."""
from .slice_checks import parse


def screen(left, right, raw, examples):
    """Each trusted example supplies length, count and expected original indices."""
    if type(examples) is not tuple or not 1 <= len(examples) <= 128:
        raise ValueError("expected 1 to 128 cases")
    seen = set()
    for entry in examples:
        if type(entry) is not tuple or len(entry) != 3:
            raise ValueError("invalid case")
        n,k,result = entry
        if (type(n) is not int or type(k) is not int or not 0 <= k <= n <= 64
                or (n,k) in seen or type(result) is not tuple or len(result)>1024
                or any(type(i) is not int or not 0 <= i < n for i in result)):
            raise ValueError("invalid or repeated case")
        seen.add((n,k))
    try:
        apply = parse(left,right,raw)
    except ValueError:
        return "unsupported"
    try:
        return "match" if all(apply(n,k)==want for n,k,want in examples) else "wrong"
    except (ValueError,ZeroDivisionError):
        return "wrong"


def replacement(left, right, original, candidate, examples):
    """Preserve the original unless it demonstrably fails and the retry matches."""
    if (screen(left,right,original,examples)=="wrong" and
            screen(left,right,candidate,examples)=="match"):
        return candidate.partition(b"\n")[0]+b"\n"
    return None
