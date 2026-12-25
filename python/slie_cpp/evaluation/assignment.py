"""Paired evaluation of correct and swapped assignments. No optimizer inputs."""
from math import fsum
from .interference import contrast, finite


def _validate(traces):
    if len(traces)!=4:
        raise ValueError("expected correct and swapped scores for two prompts")
    labels = []
    for trace in traces:
        if not trace:
            raise ValueError("empty trace")
        for target,winner,loss in trace:
            if any(type(t) is not int or t<0 for t in (target,winner)):
                raise ValueError("invalid decision")
            finite(loss)
            if loss<0:
                raise ValueError("invalid loss")
        labels.append(tuple(t for t,_,_ in trace))
    a,b,c,d = labels
    if a!=d or b!=c or a==b or len(a)!=len(b):
        raise ValueError("expected swapped equal-length alternatives")
    for left,right in (traces[:2],traces[2:]):
        for u,v in zip(left,right,strict=True):
            if u[1]!=v[1] or (u[0]==v[0] and u[2]!=v[2]):
                raise ValueError("inconsistent identical prompt prefix")
            if u[0]!=v[0]:
                break
    return a,b


def _summary(traces,stop):
    costs = [fsum(nll for _,_,nll in trace[:stop]) for trace in traces]
    left,right = costs[1]-costs[0],costs[3]-costs[2]
    # contrast uses a fixed label orientation on both prompts.
    stats = contrast([left,-right])
    return dict(gaps=[left,right],bias=stats["center"],separation=stats["separation"],
                common_loss=fsum(costs)/4,preferred=left>0 and right>0,
                exact=[all(t==w for t,w,_ in row[:stop]) for row in traces[::2]])


def compare_pair(parent,candidate):
    """Score a bound pair in order A/own, A/other, B/own, B/other.

    Callers bind prompts and checkpoint identity. No comparison here grants release.
    """
    labels = _validate(parent)
    if labels!=_validate(candidate):
        raise ValueError("assignment targets changed")
    result = {}
    for key,stop in (("opening",1),("complete",None)):
        before,after = (_summary(rows,stop) for rows in (parent,candidate))
        shifts = [new-old for old,new in zip(before["gaps"],after["gaps"],strict=True)]
        finite(*shifts)
        result[key] = dict(parent=before,candidate=after,shifts=shifts,
                           common_gain=before["common_loss"]-after["common_loss"],
                           both_improved=after["preferred"] and min(shifts)>0,
                           both_exact=all(after["exact"]))
    return result


def bind(panel):
    """Host-declared matched prompt indices in frozen case order."""
    pairs = panel.assignment_pairs
    policy = panel.completion
    if (type(pairs) is not tuple or not 1 <= len(pairs) <= 64
            or policy is None or policy.stop != "line"):
        raise ValueError("expected bounded line assignment panel")
    seen = set()
    for pair in pairs:
        if (type(pair) is not tuple or len(pair) != 2
                or any(type(i) is not int or not 0 <= i < len(panel.targets) for i in pair)):
            raise ValueError("invalid assignment indices")
        a, b = pair
        if (a == b or seen.intersection(pair) or panel.targets[a][0] != panel.targets[b][0]
                or policy.answers[a] == policy.answers[b]):
            raise ValueError("expected distinct disjoint assignments within one group")
        seen.update(pair)
    return pairs


def _requests(panel, path, build, mode):
    import subprocess

    n = len(panel.targets)
    header, offset = ("", 1) if mode == "plain" else (panel.bank.header, n + 1)
    indices = [item for a, b in bind(panel) for item in ((a, a), (a, b), (b, b), (b, a))]
    texts = [(header + panel.bank.prompts[i]).encode() + panel.completion.answers[j] + b"\n"
             for i, j in indices]
    if sum(2 * len(t) + 1 for t in texts) > 2 << 20:
        raise ValueError("assignment tokenization budget exceeded")
    output = subprocess.check_output(
        [build / "slie", "tokenize-batch", path],
        input="".join(t.hex() + "\n" for t in texts), text=True,
    )
    seq = []
    for (i, j), line in zip(indices, output.splitlines(), strict=True):
        tokens = list(map(int, line.split()))
        x = list(panel.encoded[offset + i])
        y = tokens[len(x):]
        if (tokens[:len(x)] != x or not 1 <= len(y) <= panel.completion.max_tokens
                or min(y) < 0 or y[0] != panel.targets[j][1]):
            raise ValueError("unstable assignment tokenization")
        seq.append((x, y))
    if sum(len(x) + len(y) for x, y in seq) > 65536:
        raise ValueError("assignment scoring budget exceeded")
    return seq


def capture_pairs(panel, path, build, raw, authorize):
    from ..guard_audit import scores

    result = {}
    for mode, tag in (("plain", "plain"), ("catalog", "cached")):
        if authorize:
            authorize()
        seq = _requests(panel, path, build, mode)
        if authorize:
            authorize()
        traces = scores(path, seq, build, serial=True)
        if authorize:
            authorize()
        rows = []
        for k, (a, b) in enumerate(panel.assignment_pairs):
            left, right = raw[tag][a], raw[tag][b]
            repeated = bool(left[4] and right[4] and left[3] == right[3])
            rows.append((traces[4*k:4*k+4], repeated))
        result[mode] = rows
    return result


def report(panel, records, models, comparisons):
    """Keep generated behavior distinct from token-path preferences."""
    rows = {}
    for role in ("original", "parent"):
        rows[role] = {}
        for mode in ("plain", "catalog"):
            before = records[models[role]][mode]
            after = records[models["candidate"]][mode]
            decisions = comparisons[role][mode]
            groups = {name: iter(values) for name, values in decisions.items()}
            flat = [next(groups[name]) for name, _, _ in panel.targets]
            items = []
            for pair, (base, old), (edit, new) in zip(panel.assignment_pairs, before, after, strict=True):
                result = compare_pair(base, edit)
                result["group"] = panel.targets[pair[0]][0]
                result["repeated_line"] = [old, new]
                result["generated_both_correct"] = [all(flat[i][j] for i in pair) for j in (0, 1)]
                items.append(result)
            rows[role][mode] = items
    return rows
