"""Expand host-verified continuations only. Evaluation labels never supply tokens."""

import subprocess

from .guard_audit import scores

_MAX_DECISIONS = 256
_MAX_PREFIX_TOKENS = 65536


def _prefix_cost(first, n):
    return n * first + n * (n - 1) // 2


def capacity_status(shapes, limit):
    """Check the exact expansion cost of known (prefix, continuation) lengths."""
    decisions = cost = 0
    shortest = longest = None
    for first, n in shapes:
        shortest = n if shortest is None else min(n, shortest)
        longest = n if longest is None else max(n, longest)
        decisions += n
        cost += _prefix_cost(first, n)
    # Single-token batches use the unexpanded path.
    if longest is None or longest == 1:
        return None
    if limit is None or shortest < 2 or longest > limit:
        return "sequence_mismatch"
    if decisions > _MAX_DECISIONS:
        return "decision_capacity"
    if cost > _MAX_PREFIX_TOKENS:
        return "prefix_capacity"
    return None


def interiors(records, policy):
    shapes = [(r.first, len(r.ids)-r.first) for r in records]
    status = capacity_status(shapes, policy.max_tokens if policy is not None else None)
    if status == "sequence_mismatch":
        raise PermissionError("requires complete sequence batch and stop policy")
    if status:
        raise PermissionError("sequence expansion budget exceeded")
    return tuple(r.ids[:j] for r in records for j in range(r.first + 1, len(r.ids)))


def _prompt_batches(tasks):
    # Match the CLI limits on hex-encoded stdin and rows per subprocess.
    batch = []
    size = 0
    for task in tasks:
        line = task.prompt.encode().hex() + "\n"
        if len(line) > 2 << 20:
            raise ValueError("oversized checkpoint prompt")
        if len(batch) == 4096 or size + len(line) > 2 << 20:
            yield batch
            batch = []
            size = 0
        batch.append((task, line))
        size += len(line)
    if batch:
        yield batch


def bind_tasks(model, build, tasks, policy, *, authorize=None):
    """Bind every public root to native, non-special prompt tokenization."""
    limit = policy.max_tokens if policy is not None else None
    bind_task_tokens(model, build, tasks, limit, authorize=authorize)


def bind_task_tokens(model, build, tasks, limit, *, authorize=None):
    """Bind public prompts before or after freezing the assessment."""
    tasks = tuple(tasks)
    lengths = [len(t.canonical) - 1 - t.canonical[0] for t in tasks]
    single = all(n == t.max_tokens == 1 for n, t in zip(lengths, tasks, strict=True))
    complete = limit is not None and all(
        2 <= n <= t.max_tokens == limit
        for n, t in zip(lengths, tasks, strict=True)
    )
    if not tasks or not (single or complete):
        raise ValueError("invalid checkpoint sequence budget")
    for batch in _prompt_batches(tasks):
        if authorize is not None:
            authorize()
        raw = subprocess.check_output(
            [build / "slie", "tokenize-batch", model],
            input="".join(line for _, line in batch),
            text=True,
        )
        for (task, _), line in zip(batch, raw.splitlines(), strict=True):
            expected = task.canonical[1 : 1 + task.canonical[0]]
            if line != " ".join(map(str, expected)):
                raise PermissionError("unbound sequence prompt")


def pieces(model, build, ids):
    raw = subprocess.check_output(
        [build / "slie", "token-pieces", model, *map(str, sorted(ids))], text=True
    )
    result = {}
    for line in raw.splitlines():
        index, stop, data = line.split("\t")
        if int(index) in result or stop not in ("0", "1"):
            raise ValueError("invalid token metadata")
        result[int(index)] = (stop == "1", bytes.fromhex(data))
    if result.keys() != ids:
        raise ValueError("missing token metadata")
    return result


def answer(tokens, table, stop):
    text = bytearray()
    for i, t in enumerate(tokens):
        eos, piece = table[t]
        if eos:
            ended = True
        else:
            if not piece:
                raise PermissionError("empty token")
            ended = stop == "line" and b"\n" in piece
            if ended:
                piece, _, tail = piece.partition(b"\n")
                if tail.strip(b"\n"):
                    raise PermissionError("text after line ending")
            text.extend(piece)
        if ended != (i == len(tokens) - 1):
            raise PermissionError("missing or premature stop")
    if not 0 < len(text) <= 65536:
        raise PermissionError("invalid target size")
    text.decode("utf-8")
    return bytes(text)


def _traces(model, build, seq, assessment, authorize):
    policy = assessment.completion
    expected = {
        assessment.encoded[i + 1]: (piece, policy.answers[i])
        for i, (group, _, piece) in enumerate(assessment.targets)
        if group == "repair"
    }
    authorize()
    table = pieces(model, build, {t for _, tokens in seq for t in tokens})
    for root, tokens in seq:
        text = answer(tokens, table, policy.stop)
        if (
            tuple(root) in expected
            and (table[tokens[0]][1], text) != expected[tuple(root)]
        ):
            raise PermissionError("sequence disagrees with frozen repair")
    authorize()
    measured = scores(model, seq, build)
    authorize()
    serial = scores(model, seq, build, serial=True)
    authorize()
    for batched, single in zip(measured, serial, strict=True):
        for (target, winner, _), (other, predicted, _) in zip(batched, single, strict=True):
            if target != other or (winner == target) != (predicted == target):
                raise PermissionError("schedule-dependent training role")
    return serial


def _replay(trace):
    return all(target == winner for target, winner, _ in trace)


def sequence_roles(model, build, tasks, assessment, authorize):
    """Score only canonical public continuations. The verifier still grants authority."""
    if tasks[0].max_tokens == 1:
        return {}
    roles = {}
    batch = []
    decisions = cost = 0

    def flush():
        seq = []
        for task in batch:
            n, *ids = task.canonical
            seq.append((ids[:n], ids[n:]))
        traces = _traces(model, build, seq, assessment, authorize)
        for task, trace in zip(batch, traces, strict=True):
            roles[task] = _replay(trace)
        batch.clear()

    for task in tasks:
        first = task.canonical[0]
        n = len(task.canonical) - first - 1
        size = _prefix_cost(first, n)
        if n > _MAX_DECISIONS or size > _MAX_PREFIX_TOKENS:
            raise PermissionError("sequence expansion budget exceeded")
        if decisions + n > _MAX_DECISIONS or cost + size > _MAX_PREFIX_TOKENS:
            flush()
            decisions = cost = 0
        batch.append(task)
        decisions += n
        cost += size
    flush()
    return roles


def expand(model, build, records, assessment, authorize, *, mark_responses=False):
    seq = [(list(r.ids[: r.first]), list(r.ids[r.first :])) for r in records]
    measured = _traces(model, build, seq, assessment, authorize)
    rows = []
    for r, trace in zip(records, measured, strict=True):
        if _replay(trace) != r.replay_only:
            raise PermissionError("sequence role disagrees with native parent")
        for j, (target, winner, _) in enumerate(trace, r.first):
            repair = target != winner
            row = {"x": list(r.ids[:j]), "target": target, "repair": repair}
            if mark_responses and j == r.first:
                row["response_length"] = len(trace)
            if not repair:
                row["guard"] = "confidence"
            rows.append(row)
    return rows


def check_boundaries(records, assessment, reserved):
    """Block nested prompts, even if a continuation uses an alternative tokenization."""
    roots = {r.ids[: r.first] for r in records}
    independent = set(reserved)
    for i, (group, _, _) in enumerate(assessment.targets):
        if group != "repair":
            independent.add(assessment.encoded[i + 1])
    independent.update(assessment.encoded[1 + len(assessment.targets) :])
    # Descendants form a contiguous range in lexicographic order.
    from bisect import bisect_left, bisect_right

    all_inputs = sorted(roots | independent)
    for root in roots:
        i = bisect_right(all_inputs, root)
        if i < len(all_inputs) and all_inputs[i][: len(root)] == root:
            raise PermissionError("nested sequence overlap")
    ordered = sorted(roots)
    for prefix in independent:
        i = bisect_left(ordered, prefix)
        if i < len(ordered) and ordered[i][: len(prefix)] == prefix:
            raise PermissionError("independent sequence overlap")
