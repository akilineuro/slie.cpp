"""Host check for single, closed Python expressions with a verified Boolean result.

Only use for tasks whose contract is the value of one expression on fixed
inputs. Never infer a function's general correctness from this check.
"""
import ast
from dataclasses import dataclass
import operator


@dataclass(frozen=True)
class BooleanVerdict:
    expected: bool
    observed: bool


_COMPARE = {ast.Eq: operator.eq, ast.NotEq: operator.ne, ast.Lt: operator.lt,
            ast.LtE: operator.le, ast.Gt: operator.gt, ast.GtE: operator.ge}
_SETS = {ast.BitAnd: operator.and_, ast.BitOr: operator.or_,
         ast.BitXor: operator.xor, ast.Sub: operator.sub}


def _value(node, depth=0):
    if depth > 12:
        raise ValueError

    def child(x):
        return _value(x, depth + 1)

    def collection(x):
        result = child(x)
        if type(result) is not frozenset:
            raise ValueError
        return result

    if isinstance(node, ast.Constant) and type(node.value) is bool:
        return node.value
    if isinstance(node, ast.Set):
        if not all(isinstance(x, ast.Constant) and type(x.value) in (int, str)
                   for x in node.elts):
            raise ValueError
        return frozenset(x.value for x in node.elts)
    if isinstance(node, ast.BinOp) and type(node.op) in _SETS:
        return _SETS[type(node.op)](collection(node.left), collection(node.right))
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.Not):
        return not child(node.operand)
    if isinstance(node, ast.BoolOp):
        # Check even unreachable operands. Python returns an operand, not its truth value.
        values = [child(x) for x in node.values]
        for value in values[:-1]:
            if bool(value) == isinstance(node.op, ast.Or):
                return value
        return values[-1]
    if (isinstance(node, ast.Compare) and len(node.ops) == 1
            and type(node.ops[0]) in _COMPARE):
        a, b = child(node.left), child(node.comparators[0])
        if type(a) is not type(b):
            raise ValueError
        return _COMPARE[type(node.ops[0])](a, b)
    if (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
            and node.func.attr == "isdisjoint" and len(node.args) == 1 and not node.keywords):
        return collection(node.func.value).isdisjoint(collection(node.args[0]))
    raise ValueError


def check(expected, raw):
    """Return no verdict for incomplete, unsupported or non-Boolean completions."""
    if type(expected) is not bool or type(raw) is not bytes or len(raw) > 512:
        return None
    line, end, tail = raw.partition(b"\n")
    if not end or tail.strip(b"\n") or b"\r" in line:
        return None
    try:
        tree = ast.parse(line.decode("ascii").strip(" \t"), mode="eval")
        if sum(1 for _ in ast.walk(tree)) > 96:
            return None
        value = _value(tree.body)
    except (ValueError, SyntaxError, RecursionError):
        return None
    return BooleanVerdict(expected, value) if type(value) is bool else None
