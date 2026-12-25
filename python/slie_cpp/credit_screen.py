"""Check response evidence without changing the audited gradient implementation."""
import numpy as np


def screen_responses(groups, expected_blocks):
    """Require beneficial first-order effects for every declared paired prompt.

    Input values are (masked, shared-weight) response matrices, one row per
    crossed block. Only the shared-weight matrix determines eligibility.
    No result from this screen grants authority to fit or release.
    """
    if not expected_blocks or set(groups) != set(expected_blocks):
        raise ValueError("missing or unexpected credit contexts")
    summary = {}
    eligible = True
    for name, size in expected_blocks.items():
        if type(size) is not int or size < 2:
            raise ValueError("need at least two independent blocks")
        masked, shared = (np.asarray(x) for x in groups[name])
        for scores in (masked, shared):
            if (scores.dtype.kind != "f" or scores.shape != (size, 4)
                    or not np.isfinite(scores).all() or (np.abs(scores) > 1+1e-6).any()):
                raise ValueError("invalid first-order response")
        focused = (masked.reshape(size, 2, 2) > 0).all(axis=1)
        actual = (shared.reshape(size, 2, 2) > 0).all(axis=1)
        summary[name] = {
            "pairs": 2*size,
            "both_improve": int(actual.sum()),
            "masked_only": int((focused & ~actual).sum()),
            "minimum": float(shared.min()),
        }
        eligible &= bool(actual.all())
    return {"eligible": eligible, "groups": summary}
