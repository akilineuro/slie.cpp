"""Offline checks for pure, pointwise two-argument integer expressions.

Only use cases from a trusted fixture. A match says nothing about who wrote
the tests, whether the prose agrees, or whether an adapter may be released.
"""
import keyword
import operator
import re

_NAME = re.compile(r"[a-zA-Z_][a-zA-Z_0-9]{0,127}")
_LEX = re.compile(r"[a-zA-Z_][a-zA-Z_0-9]*|[~&^|()]|[ \t]+")
_BINARY = {"&": operator.and_, "^": operator.xor, "|": operator.or_}
_PRIORITY = {"|": 1, "^": 2, "&": 3, "~": 4, "(": 0}


def _evaluate(text, values):
    # Four simultaneous probes in the order 00, 01, 10, 11.
    stack, ops = [], []

    def apply():
        op = ops.pop()
        if op == "~":
            stack[-1] = tuple(~x for x in stack[-1])
        else:
            right = stack.pop()
            stack[-1] = tuple(map(_BINARY[op], stack[-1], right))

    start = 0
    operand = True
    for match in _LEX.finditer(text):
        if start != match.start():
            raise ValueError("outside grammar")
        start = match.end()
        token = match.group()
        if token.isspace():
            continue
        if operand:
            if token in ("(", "~"):
                ops.append(token)
            elif token in values:
                stack.append(values[token])
                operand = False
            else:
                raise ValueError("missing operand")
        elif token == ")":
            while ops and ops[-1] != "(":
                apply()
            if not ops:
                raise ValueError("unbalanced close")
            ops.pop()
        elif token in _BINARY:
            while ops and _PRIORITY[ops[-1]] >= _PRIORITY[token]:
                apply()
            ops.append(token)
            operand = True
        else:
            raise ValueError("missing operator")
    if start != len(text) or operand or "(" in ops:
        raise ValueError("incomplete expression")
    while ops:
        apply()
    return stack[0]


def verdict(left, right, cases, line, ended):
    """Return pass, fail, or unknown. Never execute a completion."""
    if (ended is not True or type(line) is not str or len(line)>256
            or any(type(k) is not str or not _NAME.fullmatch(k) or keyword.iskeyword(k)
                   for k in (left,right)) or left == right):
        return "unknown"
    if type(cases) not in (tuple,list) or len(cases)!=4:
        return "unknown"
    expected = {}
    for case in cases:
        if (type(case) not in (tuple,list) or len(case)!=3 or
                any(type(v) is not int or v not in (0,1) for v in case)):
            return "unknown"
        x,y,z = case
        expected[x,y] = z
    if len(expected)!=4:
        return "unknown"
    try:
        found = _evaluate(line,{left:(0,0,1,1),right:(0,1,0,1)})
    except ValueError:
        return "unknown"
    return "pass" if found == tuple(expected[k] for k in sorted(expected)) else "fail"


def select(left, right, cases, original, retry):
    def check(row):
        return verdict(left,right,cases,row["line"],row["ended"])
    if check(original) == "fail" and retry is not None and check(retry) == "pass":
        return retry
    return original
