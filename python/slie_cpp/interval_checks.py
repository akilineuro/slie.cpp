"""Additional certificates for counting consecutive integers with lower < upper."""
import re

from . import formula_checks


def verdict(left,right,grid,raw):
    """Accept a constant sum over a unit range by proving its exact cardinality.

    Requires ordered integer inputs, normal Python builtins and a trusted
    quadratic specification. This checks values, never resource usage.
    """
    result=formula_checks.grid_verdict(left,right,grid,raw)
    if result!="unknown" or type(raw) is not bytes or len(raw)>4096:
        return result
    line,sep,_=raw.partition(b"\n")
    if not sep or len(line)>128 or not line.startswith(b" ") or not line.isascii():
        return "unknown"
    if any(type(x) is not str or not x.isascii() or not x.isidentifier()
           or x in ("range","sum","__debug__") for x in (left,right)):
        return "unknown"
    if type(grid) not in (list,tuple) or not formula_checks._quadratic_grid(grid) or any(x>=y for x,y,_ in grid):
        return "unknown"
    # Deliberately require the exact syntax, including balanced optional brackets.
    pattern=(r"sum\((\[)?([1-9][0-9]{0,3}) for i in range\("+re.escape(left)+
             r"( \+ 1)?, "+re.escape(right)+r"( \+ 1)?\)(?(1)\])\)")
    match=re.fullmatch(pattern,line.decode("ascii").strip(" \t"))
    if not match:
        return "unknown"
    _,amount,start,stop=match.groups()
    # Even the shortest interval admits a nonnegative length for all four forms.
    delta=int(bool(stop))-int(bool(start))
    expression=f" {amount} * ({right} - {left} + {delta})\n".encode("ascii")
    return formula_checks.grid_verdict(left,right,grid,expression)
