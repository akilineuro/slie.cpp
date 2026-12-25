"""Read-only planning for a fixed next-token decision in a validated dense graph."""
from dataclasses import dataclass
import math


@dataclass(frozen=True)
class DecisionPath:
    output_pair_fixed: bool
    internal: tuple[str, ...]


def _validate_output(graph, editable_rows):
    head = graph.nodes[-1]
    rows = tuple(editable_rows)
    if (head.op != "last_linear" or not head.tensors or not rows
            or any(type(t) is not int or not 0 <= t < head.width for t in rows)):
        raise ValueError("invalid output rows")
    if any(head.tensors[0] in node.tensors for node in graph.nodes[:-1]):
        raise ValueError("output matrix is shared upstream")
    return head, frozenset(rows)


def plan_decision(graph, editable_rows, target, rival, *, earlier):
    """Identify structural possibilities, without assuming a nonzero causal effect.

    Earlier positions can affect the last position only through a later
    attention key or value path. A query only changes its own attention row.
    """
    head, rows = _validate_output(graph, editable_rows)
    if (type(earlier) is not bool or target == rival
            or any(type(t) is not int or not 0 <= t < head.width for t in (target,rival))):
        raise ValueError("invalid output decision")
    needed = {head.name}
    crosses = set()
    eligible = []
    for node in reversed(graph.nodes):
        if node.name not in needed:
            continue
        if node.family and (not earlier or node.name in crosses):
            eligible.append(node.tensors[0])
        needed.update(node.inputs)
        if node.name in crosses:
            crosses.update(node.inputs)
        elif node.op == "causal_attention":
            if len(node.inputs) != 3:
                raise ValueError("unknown attention dependencies")
            crosses.update(node.inputs[1:])
    return DecisionPath(target not in rows and rival not in rows, tuple(reversed(eligible)))


def select_projection(candidates, contrasts, measure):
    """Maximize the minimum signed lift less absolute control lift.

    Exact pruning uses a partial minimum as an upper bound. Stable input
    order resolves ties. A nonpositive score cannot support a recommendation.
    """
    candidates, contrasts = tuple(candidates), tuple(contrasts)
    if not candidates or not contrasts or len(set(candidates)) != len(candidates):
        raise ValueError("missing or duplicate paths")
    def score(key, case):
        lift, control = measure(key,case)
        adjusted = lift - abs(control)
        if not math.isfinite(adjusted):
            raise ValueError("invalid causal evidence")
        return adjusted
    bounds = {k:score(k,contrasts[0]) for k in candidates}
    best, value = None, -math.inf
    calls = len(bounds)
    for key in sorted(bounds,key=bounds.get,reverse=True):
        current = bounds[key]
        if current <= value:
            break
        for case in contrasts[1:]:
            current = min(current,score(key,case))
            calls += 1
            if current <= value:
                break
        if current > value:
            best, value = key, current
    return dict(projection=best, minimum=value, supported=value>0, probes=calls,
                eligible=len(candidates))


def transfer_capacity(graph, editable_rows, decisions, minimum):
    """Upper bound on new first-token successes for fixed approved planning prompts.

    Decisions contain only the required token and measured parent winner.
    An editable competitor can fall below the target, so that case must
    remain undecided. A possible gain is never evidence of improvement.
    """
    head, rows = _validate_output(graph, editable_rows)
    pairs = tuple(decisions)
    if type(minimum) is not int or not 1 <= minimum <= len(pairs):
        raise ValueError("invalid transfer requirement")
    fixed = misses = 0
    vocab = head.width
    for target, winner in pairs:
        if any(type(t) is not int or not 0 <= t < vocab for t in (target,winner)):
            raise ValueError("invalid planning token")
        if target == winner:
            continue
        misses += 1
        fixed += target not in rows and winner not in rows
    ceiling = misses-fixed
    return dict(count=len(pairs), misses=misses, fixed=fixed, maximum_gains=ceiling,
                minimum=minimum, reason=("no_headroom" if misses < minimum else
                                        "fixed_output_order" if ceiling < minimum else "undetermined"))
