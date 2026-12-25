"""Offline subject comparisons. No answer labels or fitted classifier."""


def endpoint(text, subject, tokens, pieces):
    """Return the final token of one exact, byte-aligned mention."""
    from .subject_scope import span_tokens

    if not subject or text.count(subject) != 1:
        raise ValueError("expected exactly one subject")
    start = text.index(subject)
    stop = start + len(subject)
    hits = span_tokens(text, tokens, pieces, start, stop)
    if len(hits) < 2 or not hits[-1][1]:
        raise ValueError("expected a complete multi-token subject")
    offset = 0
    for i, t in enumerate(tokens):
        offset += len(pieces[t])
        if offset == stop:
            return i
    raise ValueError("token crosses subject boundary")


def compare(reference, query):
    """Compare each name with all other names in the same final-token group."""
    import numpy as np

    a, b = (np.asarray(x, dtype=np.float64) for x in (reference, query))
    if a.ndim != 2 or a.shape != b.shape or len(a) < 2 or a.shape[1] == 0:
        raise ValueError("expected matching groups of vectors")

    def unit(x):
        norm = np.linalg.norm(x, axis=-1, keepdims=True)
        if not np.isfinite(norm).all() or (norm <= 0).any():
            raise ValueError("invalid state")
        return x / norm

    a, b = unit(a), unit(b)
    same = a @ a.T
    cross = a @ b.T
    rows = []
    for i in range(len(a)):
        others = [j for j in range(len(a)) if i != j]
        matched = cross[i, i]
        # An answer-independent comparison. A common shift for all query
        # names cancels when comparing the two candidate identities.
        diffs = (a[i] - a[others]) * (b[i] - b[others])
        rows.append(
            {
                "matched": float(matched),
                "within_query": float(matched - max(cross[i, others])),
                "against_reference": float(matched - max(same[i, others])),
                "pair_changes": diffs.sum(axis=1).tolist(),
            }
        )
    return rows


def summarize(rows, tolerance=1e-6):
    import math

    if not rows or not math.isfinite(tolerance) or tolerance < 0:
        raise ValueError("invalid comparison")
    metrics = {}
    for key in ("within_query", "against_reference", "pair_changes"):
        values = [min(r[key]) if key == "pair_changes" else r[key] for r in rows]
        if not all(map(math.isfinite, values)):
            raise ValueError("invalid difference")
        metrics[key] = {
            "count": len(values),
            "wins": sum(v > tolerance for v in values),
            "ties": sum(abs(v) <= tolerance for v in values),
            "worst": min(values),
            "mean": sum(values) / len(values),
        }
    return metrics


def movement(original, donor, changed):
    """Compare centered logit shifts to remove common offsets."""
    import numpy as np

    a, b, c = (np.asarray(v, dtype=float) for v in (original, donor, changed))
    if (
        a.ndim != 1
        or a.shape != b.shape
        or a.shape != c.shape
        or not np.isfinite([a, b, c]).all()
    ):
        raise ValueError("invalid logit vectors")
    target = b - a
    target -= target.mean()
    shift = c - a
    shift -= shift.mean()
    size = np.linalg.norm(target)
    if size <= 1e-10:
        raise ValueError("no reference movement")
    return {
        "distance_ratio": float(np.linalg.norm(shift - target) / size),
        "projection": float(shift @ target / size**2),
        "natural_change": bool(a.argmax() != b.argmax()),
        "winner_changed": bool(a.argmax() != c.argmax()),
        "matches_donor": bool(b.argmax() == c.argmax()),
    }
