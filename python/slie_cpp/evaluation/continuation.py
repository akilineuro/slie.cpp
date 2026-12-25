"""Offline paired diagnostics for canonical traces including fused line endings."""


def paired_content(before, after, answers, table):
    """Separate changes in greedy content from stops conditional on correct content.

    A token containing answer bytes plus a newline is not a separate stop.
    """
    from ..sequence_targets import answer

    if not answers:
        raise ValueError("empty assessment")
    groups = {k: [] for k in ("content", "conditional_stop", "exact")}
    fused = []
    for i, (old, new, tokens) in enumerate(zip(before, after, answers, strict=True)):
        if len(tokens) < 2 or len(tokens) != len(old) or len(old) != len(new):
            raise ValueError("missing canonical decisions")
        text = answer(tokens, table, "line")
        separate = b"".join(table[t][1] for t in tokens[:-1]) == text
        if any(type(flag) is not bool for seq in (old, new) for flag in seq):
            raise ValueError("expected correctness flags")
        if not separate:
            fused.append(i)
        groups["content"].append((all(old[:-1]), all(new[:-1])))
        groups["conditional_stop"].append((old[-1], new[-1]))
        groups["exact"].append((all(old), all(new)))

    def stats(pairs):
        return dict(
            parent=sum(a for a, b in pairs),
            correct=sum(b for a, b in pairs),
            gained=[i for i, (a, b) in enumerate(pairs) if b and not a],
            lost=[i for i, (a, b) in enumerate(pairs) if a and not b],
        )

    result = {"exact": stats(groups["exact"]), "fused": fused}
    for name in ("content", "conditional_stop"):
        indices = [i for i in range(len(answers)) if i not in fused]
        summary = stats([groups[name][i] for i in indices])
        for key in ("gained", "lost"):
            summary[key] = [indices[i] for i in summary[key]]
        result[name] = dict(summary, count=len(indices))
    gained = result["exact"]["gained"]
    result["fused_gains"] = [i for i in gained if i in fused]
    gained = [i for i in gained if i not in fused]
    result["stop_only_gains"] = [i for i in gained if groups["content"][i][0]]
    result["new_content_gains"] = [i for i in gained if not groups["content"][i][0]]
    return result
