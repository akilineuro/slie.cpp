"""Differential testing for local string compatibility work, without eval or exec."""

import ast
import inspect
import itertools
import random

from .session_learning import CodingRequest, Verdict


class Unsupported(ValueError):
    pass


METHODS = {
    name: getattr(str, name)
    for name in (
        "startswith",
        "endswith",
        "replace",
        "lstrip",
        "rstrip",
        "strip",
        "find",
        "rfind",
        "count",
        "lower",
        "upper",
        "capitalize",
        "swapcase",
        "title",
        "casefold",
        "isalpha",
        "isdigit",
        "isspace",
    )
}


def interpret(node, env):
    if isinstance(node, ast.Name) and node.id in env:
        return env[node.id]
    if isinstance(node, ast.Constant):
        if type(node.value) is str and len(node.value) <= 32:
            return node.value
        if type(node.value) is int and 0 <= node.value <= 128:
            return node.value
        if node.value is None:
            return None
    if isinstance(node, ast.IfExp):
        return interpret(node.body if interpret(node.test, env) else node.orelse, env)
    if isinstance(node, ast.Subscript):
        return interpret(node.value, env)[interpret(node.slice, env)]
    if isinstance(node, ast.Slice):
        return slice(
            *(
                interpret(v, env) if v else None
                for v in (node.lower, node.upper, node.step)
            )
        )
    if isinstance(node, ast.UnaryOp):
        x = interpret(node.operand, env)
        if isinstance(node.op, ast.USub):
            return -x
        if isinstance(node.op, ast.Not):
            return not x
    if isinstance(node, ast.BoolOp):
        for child in node.values:
            x = interpret(child, env)
            if bool(x) == isinstance(node.op, ast.Or):
                break
        return x
    if isinstance(node, ast.BinOp):
        x, y = interpret(node.left, env), interpret(node.right, env)
        if isinstance(node.op, ast.Sub):
            return x - y
        if isinstance(node.op, ast.Add):
            return x + y
    if isinstance(node, ast.Compare) and len(node.ops) == 1:
        x, y = interpret(node.left, env), interpret(node.comparators[0], env)
        op = node.ops[0]
        if isinstance(op, ast.Eq):
            return x == y
        if isinstance(op, ast.NotEq):
            return x != y
        if isinstance(op, ast.Gt):
            return x > y
        if isinstance(op, ast.Lt):
            return x < y
        if isinstance(op, ast.In):
            return x in y
    if isinstance(node, ast.Call) and not node.keywords:
        args = [interpret(v, env) for v in node.args]
        if isinstance(node.func, ast.Name) and node.func.id == "len":
            return len(*args)
        if isinstance(node.func, ast.Attribute) and node.func.attr in METHODS:
            s = interpret(node.func.value, env)
            if (
                not isinstance(s, str)
                or len(s) > 128
                or any(isinstance(a, str) and len(a) > 128 for a in args)
            ):
                raise Unsupported
            result = METHODS[node.func.attr](s, *args)
            if isinstance(result, str) and len(result) > 128:
                raise Unsupported
            return result
    raise Unsupported


def cases(arity, stage):
    if stage == "development":
        words = [
            "".join(x) for n in range(4) for x in itertools.product("ab", repeat=n)
        ]
        yield from itertools.product(words, repeat=arity)
        return
    rng = random.Random({"confirmation": 101, "evaluation": 827}[stage])
    if arity == 1:
        # Sweep character categories where ASCII-only checks can miss differences.
        for i in range(1024):
            yield (chr(i),)
    for _ in range(192):
        s = "".join(rng.choices("aZé 9_🙂ßΣ", k=rng.randrange(1, 33)))
        i = rng.randrange(len(s) + 1)
        yield (s, rng.choice(["", s, s[:i], s[i:], "Z", s + s]))[:arity]


def check_expression(reference, names, answer, stage):
    try:
        code = answer.strip()
        if not code or len(code) > 512:
            raise Unsupported
        tree = ast.parse(code, mode="eval").body
        nodes = list(ast.walk(tree))
        if len(nodes) > 64:
            raise Unsupported
        allowed = (
            ast.Name,
            ast.Load,
            ast.Constant,
            ast.IfExp,
            ast.Subscript,
            ast.Slice,
            ast.UnaryOp,
            ast.USub,
            ast.Not,
            ast.BoolOp,
            ast.And,
            ast.Or,
            ast.BinOp,
            ast.Add,
            ast.Sub,
            ast.Compare,
            ast.Eq,
            ast.NotEq,
            ast.Gt,
            ast.Lt,
            ast.In,
            ast.Call,
            ast.Attribute,
        )
        for n in nodes:
            if not isinstance(n, allowed):
                raise Unsupported
            if isinstance(n, ast.Call) and not (
                isinstance(n.func, ast.Attribute)
                or isinstance(n.func, ast.Name)
                and n.func.id == "len"
            ):
                raise Unsupported
            if isinstance(n, ast.Attribute) and n.attr not in METHODS:
                return Verdict(
                    False,
                    f"{n.attr} is unavailable. Use Python 3.8 string operations and slicing.",
                )
            if isinstance(n, ast.Name) and n.id not in (*names, "len"):
                raise Unsupported
        for inputs in cases(len(names), stage):
            expected = reference(*inputs)
            actual = interpret(tree, dict(zip(names, inputs, strict=True)))
            if type(actual) != type(expected) or actual != expected:
                return Verdict(
                    False, f"For {inputs!r} expected {expected!r}, got {actual!r}."
                )
    except (
        ValueError,
        TypeError,
        IndexError,
        SyntaxError,
        OverflowError,
        RecursionError,
    ):
        return Verdict(
            False,
            "Invalid or unsupported expression. Use built-in string methods, len, slicing and conditional expressions.",
        )
    return Verdict(True)


def request(method, scope, *, receiver="text", alias=None):
    if not receiver.isidentifier() or not (alias or method).isidentifier():
        raise ValueError("identifier required")
    if method not in (
        "removeprefix",
        "removesuffix",
        "upper",
        "lower",
        "capitalize",
        "title",
        "swapcase",
        "casefold",
    ):
        raise ValueError("unsupported method")
    reference = getattr(str, method)
    params = list(inspect.signature(reference).parameters)[1:]
    names = [receiver, *params]

    if len(names) > 2 or len(set(names)) != len(names) or receiver == "len":
        raise ValueError("unsupported arity")
    doc = inspect.getdoc(reference).splitlines()[0]
    signature = ", ".join(f"{n}: str" for n in names)
    prompt = f'def {alias or method}({signature}) -> str:\n    """Python 3.8 compatibility. {doc}"""\n    return'

    def check(answer, stage):
        return check_expression(reference, names, answer, stage)

    return CodingRequest(prompt, check, scope, public=True)
