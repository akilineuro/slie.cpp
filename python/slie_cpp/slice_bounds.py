"""One opt-in structural edit for a verified slice error, without executing text."""
import ast

from .slice_checks import parse, verify


def exchange(left,right,raw,primary,independent):
    """Try exchanging the two bounds of one top-level slice, keeping the step.

    Return a candidate only after two host-supplied oracles agree on the
    original failure and the new line passes both over 0 <= k <= n <= 64.
    Unsupported syntax, correct originals and failed edits return None.
    The caller remains responsible for authorization and wider validation.
    """
    def assess(line):
        a,b = [verify(left,right,line,oracle,limit=64) for oracle in (primary,independent)]
        if a!=b:
            raise ValueError("inconsistent slice verdicts")
        return a.status

    return _exchange(raw,assess)


def prepare(primary,independent):
    """Build a reusable exchange(left,right,raw) for two fixed, pure index rules.

    Supply trusted rules for a single task. Build a new checker whenever either
    rule changes. No generated text, identifiers or request results are retained.
    """
    def validated(indices,n):
        if (type(indices) is not tuple or len(indices)>1024 or
                any(type(i) is not int or not 0<=i<n for i in indices)):
            raise ValueError("invalid expected indices")
        return indices

    rows = []
    for n in range(65):
        for k in range(n+1):
            expected = validated(primary(n,k),n)
            if validated(independent(n,k),n)!=expected:
                raise ValueError("inconsistent slice rules")
            rows.append((n,k,expected))
    table = tuple(rows)

    def prepared(left,right,raw):
        def assess(line):
            try:
                apply = parse(left,right,line)
            except ValueError:
                return "unsupported"
            try:
                for n,k,expected in table:
                    if apply(n,k)!=expected:
                        return "wrong"
            except (ValueError,ZeroDivisionError):
                return "wrong"
            return "pass"
        return _exchange(raw,assess)
    return prepared


def _exchange(raw,assess):
    if type(raw) is not bytes or len(raw)>193 or raw.count(b"\n")!=1 or not raw.endswith(b"\n"):
        return None

    if assess(raw)!="wrong":
        return None
    # The restricted interpreter has already accepted the entire expression.
    node = ast.parse(raw.strip().decode("ascii"),mode="eval").body
    if not isinstance(node,ast.Subscript) or not isinstance(node.slice,ast.Slice):
        return None
    bounds = node.slice
    if bounds.lower is None and bounds.upper is None:
        return None
    bounds.lower,bounds.upper = bounds.upper,bounds.lower
    candidate = b" "+ast.unparse(node).encode("ascii")+b"\n"
    if assess(candidate)=="pass":
        return candidate
    return None
