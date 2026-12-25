"""Extract guarded transformations from public, verified string session repairs."""

import ast
from copy import deepcopy
from string import ascii_lowercase

from .secret_exclusion import excluded
from .session_learning import Experience
from .string_compat import request


def rename(tree, source, target):
    mapping = dict(zip(source, target, strict=True))
    result = deepcopy(tree)
    for node in ast.walk(result):
        if isinstance(node, ast.Name):
            node.id = mapping.get(node.id, node.id)
    return result


def verified(task, code):
    return not excluded(task.prompt, code.encode()) and all(
        task.check(code, stage).passed for stage in ("development", "confirmation")
    )


def extract(row, scope):
    """Only accept exact public contracts reconstructed from the host library."""
    if not row.repair or excluded(row.prompt, row.answer.encode()):
        return None
    try:
        fn = ast.parse(row.prompt + " None").body[0]
        if not isinstance(fn, ast.FunctionDef):
            return None
        task = request(fn.name, scope)
        tree = ast.parse(row.answer.strip(), mode="eval").body
    except (ValueError, SyntaxError, IndexError, RecursionError):
        return None
    if (
        task.prompt != row.prompt
        or not isinstance(tree, ast.IfExp)
        or not verified(task, row.answer)
    ):
        return None
    if any(isinstance(n, ast.Constant) for n in ast.walk(tree)):
        return None
    names = [a.arg for a in fn.args.args]
    if len(names) != 2 or not set(names) <= {
        n.id for n in ast.walk(tree) if isinstance(n, ast.Name)
    }:
        return None
    if isinstance(tree.test, ast.UnaryOp) and isinstance(tree.test.op, ast.Not):
        tree.test = tree.test.operand
        tree.body, tree.orelse = tree.orelse, tree.body
    if not verified(task, ast.unparse(tree)):
        return None
    # Reject shortcuts that pass without a branch or with the opposite condition.
    alternatives = (
        tree.body,
        tree.orelse,
        ast.IfExp(tree.test, tree.orelse, tree.body),
        rename(tree, names, names[::-1]),
    )
    if any(task.check(ast.unparse(t), "development").passed for t in alternatives):
        return None
    return fn.name, names, rename(tree, names, ["arg0", "arg1"])


def generalize(records, scope, *, limit=8):
    """Fit at most limit additional instantiations across the entire session."""
    if type(limit) is not int or not 0 <= limit <= 16:
        raise ValueError("invalid expansion limit")
    remaining = min(limit, 64 - len(records))
    seen = {r.prompt for r in records}
    batch = list(records)
    rules = []
    for i, row in enumerate(records):
        result = extract(row, scope)
        if result is None:
            continue
        method, names, rule = result
        rules.append(
            {
                "condition": ast.unparse(rule.test),
                "transform": ast.unparse(rule.body),
                "fallback": ast.unparse(rule.orelse),
            }
        )
        for j, receiver in enumerate([names[0], *ascii_lowercase]):
            if j and remaining <= 0:
                break
            if receiver == names[1]:
                continue
            alias = method if j % 2 == 0 else method + "_" + receiver
            task = request(method, scope, receiver=receiver, alias=alias)
            if j and task.prompt in seen:
                continue
            answer = " " + ast.unparse(
                rename(rule, ["arg0", "arg1"], [receiver, names[1]])
            )
            if not verified(task, answer):
                raise ValueError("invalid rule instance")
            instance = Experience(task.prompt, answer, True)
            if j:
                seen.add(task.prompt)
                batch.append(instance)
                remaining -= 1
            else:
                batch[i] = instance
    return tuple(batch), rules
