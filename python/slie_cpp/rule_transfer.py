"""Build paired public contracts and compose solutions inside the session worker."""

import ast
from string import ascii_lowercase

from .principles import extract, rename, verified
from .session_learning import CodingRequest, Experience
from .string_compat import check_expression, request


def contract(
    method, scope, receiver, alias, outer=None, *, reverse=False, neutral=False
):
    base = request(method, scope, receiver=receiver, alias=alias)
    fn = ast.parse(base.prompt + " None").body[0]
    names = [a.arg for a in fn.args.args]
    if len(names) != 2:
        raise ValueError("binary contract required")
    first = getattr(str, method)
    prompt = base.prompt
    if neutral:
        prompt = prompt.replace(names[1] + ": str", "arg: str", 1)
        names[1] = "arg"
        if len(set(names)) != 2:
            raise ValueError("duplicate argument")
    if outer:
        unary = request(outer, scope)
        other = ast.parse(unary.prompt + " None").body[0]
        if len(other.args.args) != 1:
            raise ValueError("unary operation required")
        second = getattr(str, outer)
        doc = ast.get_docstring(fn)
        extra = ast.get_docstring(other).removeprefix("Python 3.8 compatibility. ")
        if reverse:
            combined = (
                "Python 3.8 compatibility. First on the input string, "
                + extra
                + " Then "
                + doc.removeprefix("Python 3.8 compatibility. ")
            )
        else:
            combined = doc + " Then on the result, " + extra
        prompt = prompt.replace(doc, combined)

    def reference(x, y):
        if outer is None:
            return first(x, y)
        if reverse:
            return first(second(x), y)
        return second(first(x, y))

    def check(code, stage):
        return check_expression(reference, names, code, stage)

    return CodingRequest(prompt, check, scope, public=True)


class Substitute(ast.NodeTransformer):
    def __init__(self, expression):
        self.expression = expression

    def visit_Name(self, node):
        return self.expression if node.id == "text" else node


def paired_batch(records, scope):
    repairs = [r for r in records if r.repair]
    if len(repairs) != 1:
        raise ValueError("one verified rule required")
    result = extract(repairs[0], scope)
    if result is None:
        raise ValueError("no guarded rule")
    method, names, rule = result
    guards = [r for r in records if not r.repair]
    batch = list(guards)

    def add(receiver, aliases, outer=None, solution=None):
        tree = rename(rule, ["arg0", "arg1"], [receiver, names[1]])
        if solution is not None:
            tree = Substitute(tree).visit(ast.parse(solution.strip(), mode="eval").body)
        answer = " " + ast.unparse(tree)
        for alias in aliases:
            task = contract(method, scope, receiver, alias, outer)
            if not verified(task, answer):
                raise ValueError("unverified composition")
            batch.append(Experience(task.prompt, answer, True))

    for i, receiver in enumerate([names[0], *ascii_lowercase[:2]]):
        tag = ascii_lowercase[i + 10]
        add(receiver, [method, tag, tag + "_" + method])
    trained = []
    for guard in guards:
        fn = ast.parse(guard.prompt + " None").body[0]
        if not isinstance(fn, ast.FunctionDef):
            continue
        unary = request(fn.name, scope)
        if unary.prompt != guard.prompt or not verified(unary, guard.answer):
            continue
        add(names[0], [method + "_then_" + fn.name, "k"], fn.name, guard.answer)
        trained.append(fn.name)
        if len(trained) == 2:
            break
    return tuple(batch), trained


def ordered_batch(records, scope):
    """Derive both orders from verified programs and reject indistinguishable pairs."""
    repairs = [r for r in records if r.repair]
    if len(repairs) != 1:
        raise ValueError("one verified repair required")
    parsed = extract(repairs[0], scope)
    if parsed is None:
        raise ValueError("no verified conditional")
    method, names, rule = parsed
    guards = [r for r in records if not r.repair]
    batch = list(guards)
    trained = []
    receiver = names[0]
    opaque = next(c for c in ascii_lowercase if c not in names and c != method)

    def render(task, op=None, reverse=False):
        fn = ast.parse(task.prompt + " None").body[0]
        params = [a.arg for a in fn.args.args]
        tree = rename(rule, ["arg0", "arg1"], params)
        if op is not None:
            unary = rename(op, ["text"], [params[0]])
            if reverse:
                tree = Substitute(unary).visit(tree)
            else:
                tree = Substitute(tree).visit(unary)
        answer = " " + ast.unparse(tree)
        if not verified(task, answer):
            raise ValueError("invalid derived program")
        return Experience(task.prompt, answer, True)

    for neutral in (False, True):
        for alias in (method, opaque):
            task = contract(method, scope, receiver, alias, neutral=neutral)
            batch.append(render(task))
    for guard in guards:
        fn = ast.parse(guard.prompt + " None").body[0]
        if not isinstance(fn, ast.FunctionDef) or len(fn.args.args) != 1:
            continue
        task = request(fn.name, scope)
        if task.prompt != guard.prompt or not verified(task, guard.answer):
            raise ValueError("untrusted unary")
        op = ast.parse(guard.answer.strip(), mode="eval").body
        additions = []
        for neutral in (False, True):
            orders = []
            for rev in (False, True):
                alias = (
                    opaque
                    if neutral
                    else "_then_".join((fn.name, method) if rev else (method, fn.name))
                )
                t = contract(
                    method,
                    scope,
                    receiver,
                    alias,
                    fn.name,
                    reverse=rev,
                    neutral=neutral,
                )
                orders.append((t, render(t, op, rev)))
            if any(
                verified(t, orders[1 - i][1].answer)
                for i, (t, row) in enumerate(orders)
            ):
                break
            additions.extend(row for _, row in orders)
        if len(additions) == 4:
            trained.append(fn.name)
            batch.extend(additions)
        if len(trained) == 2:
            break
    if not trained:
        raise ValueError("no distinct verified orders")
    return tuple(batch), trained
