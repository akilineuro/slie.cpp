"""Host-only input diagnostics for explicitly approved public constant lookups."""

from .acquisition_bank import separate_roots
from .evaluation.engine import sha
from .fact_learning import FactGrant, _fact_parent

_FORMS = {
    "lookup": "Ignore {other}. Report the integer value of {name}.\nValue =",
    "lookup_first": "Report the integer value of {name}. Ignore {other}.\nValue =",
    "request": "Which number is assigned to {name} rather than {other}?\nAnswer:",
    "request_last": "Which number is assigned not to {other} but to {name}?\nAnswer:",
    "field": "Use field {name} and skip {other}.\nRecorded number:",
    "field_last": "Skip field {other} and use {name}.\nRecorded number:",
}


def questions(names, header, *, form="lookup"):
    """Render all ordered distinct pairs in context, rotation, subject order."""
    if (
        form not in _FORMS
        or type(names) is not tuple
        or not 3 <= len(names) <= 8
        or any(type(n) is not str or not n for n in names)
        or len(set(names)) != len(names)
        or type(header) is not str
        or not header.strip()
        or len(header) > 4096
        or any(name in header for name in names)
    ):
        raise ValueError("expected distinct symbols and a neutral public header")
    ordered = sorted(names)
    return tuple(
        (
            name,
            prefix
            + _FORMS[form].format(other=ordered[(i + shift) % len(names)], name=name),
        )
        for prefix in ("", header)
        for shift in range(1, len(names))
        for i, name in enumerate(ordered)
    )


def _authorize(deployment, grants, scope, parent):
    with deployment._lock:
        deployment._constant_scope(scope)
        deployment._purge()
        if (
            deployment._shared
            or deployment._mode != "auto"
            or deployment._paused
            or any(
                g not in deployment._fact_grants
                or g.parent != parent
                or not g.task.authorized_for(scope)
                or deployment._constants.live.get(g.revision.name) is not g.revision
                for g in grants
            )
        ):
            raise PermissionError("unavailable variant authority")
        with _fact_parent(deployment, parent) as slot:
            return deployment._revision, slot


def _bind(grants, header, reserved, *, form="lookup"):
    indexed = {g.task.prompt: g for g in grants}
    symbols = {g.revision.name: g.revision.value for g in grants}
    if len(set(symbols.values())) != len(symbols):
        raise ValueError("subject changes require distinct verified values")
    expected = questions(tuple(symbols), header, form=form)
    if len(indexed) != len(grants) or len(expected) != len(grants):
        raise ValueError("incomplete contrast set")
    roots = []
    answers = {}
    for subject, prompt in expected:
        g = indexed.get(prompt)
        if g is None or g.revision.name != subject:
            raise PermissionError("lookup does not bind the requested subject")
        n, *tokens = g.task.canonical
        x, y = tuple(tokens[:n]), tuple(tokens[n:])
        if answers.setdefault(subject, y) != y:
            raise ValueError("inconsistent canonical answer")
        roots.append(x)
    if len(set(answers.values())) != len(symbols):
        raise ValueError("canonical answers collide")
    if any(set(y[:-1]).intersection(x) for y in answers.values() for x in roots):
        raise ValueError("answer token exposed in prompt")
    if (
        type(reserved) is not tuple
        or not reserved
        or any(
            type(x) is not tuple or not x or any(type(t) is not int or t < 0 for t in x)
            for x in reserved
        )
    ):
        raise ValueError("missing reserved prompts")
    separate_roots(roots, reserved)
    if sum(map(len, roots)) > 8192 or any(
        sum(map(len, roots[i : i + len(symbols)])) > 512
        for i in range(0, len(roots), len(symbols))
    ):
        raise ValueError("variant token budget exceeded")
    return tuple(roots), len(symbols)


def inspect(
    deployment,
    model,
    grants,
    *,
    scope,
    parent,
    header,
    reserved,
    guard_ids,
    key,
    budget,
    capture,
):
    """Check one graph source. Never issue a training grant or return factors.

    The trusted host supplies approved public guard IDs, all reserved prompt
    roots and a native capture function taking (model,key,rows,last_only).
    """
    import numpy as np

    from . import Engine
    from .factor_plan import check_budget
    from .input_span import protected_inputs, subject_response

    check_budget(budget)
    if (
        type(grants) is not tuple
        or not 12 <= len(grants) <= 112
        or any(type(g) is not FactGrant for g in grants)
    ):
        raise ValueError("invalid fact grant set")
    stamp = _authorize(deployment, grants, scope, parent)
    if (
        type(guard_ids) is not tuple
        or not guard_ids
        or type(reserved) is not tuple
        or not reserved
    ):
        raise ValueError("public controls and reserved inputs required")
    roots, n = _bind(grants, header, reserved + guard_ids)
    separate_roots(guard_ids, reserved)
    if sum(map(len, guard_ids)) > 512 or sha(model) != parent:
        raise PermissionError("control budget or parent mismatch")
    with Engine(model, q8=True, slots=1024, concurrency=1) as engine:
        layout = engine.model_layout()
    if key not in layout.computation_graph().candidates:
        raise ValueError("unknown graph projection")
    width, rows = layout.tensors[key].shape[:2]
    cost = 2 * n * (width + rows)
    if cost > budget or 2 * n > min(width, rows):
        raise ValueError("insufficient factor budget")

    def check():
        if stamp != _authorize(deployment, grants, scope, parent):
            raise PermissionError("changed variant policy")

    def read(ids, last):
        check()
        values = np.asarray(capture(model, key, ids, last))
        check()
        if values.shape != (len(ids) if last else sum(map(len, ids)), width):
            raise ValueError("incomplete projection capture")
        return values

    guards = read(guard_ids, False)
    anchors = np.vstack([read(roots[i : i + n], True) for i in range(0, len(roots), n)])
    high, low, stats = protected_inputs(guards, anchors.reshape(-1, n, width))
    matrix, _ = subject_response(high, low, anchors, n)
    error = float(abs(matrix - np.tile(np.eye(n), (len(roots) // n, 1))).max())
    if error >= 1e-9 or sha(model) != parent:
        raise PermissionError("unreliable or stale variant measurements")
    check()
    return {
        **stats,
        "subjects": n,
        "variants": len(roots) // n,
        "elements": cost,
        "max_error": error,
    }
