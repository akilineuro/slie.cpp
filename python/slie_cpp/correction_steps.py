"""Select causal decision points from already verified training traces."""


def shared_steps(original, target, attempts):
    """Return the first divergence and later divergences reproduced by every run.

    The caller must check the complete target and all failures independently.
    A divergence is supervised only at a prefix shared with the target.
    No values beyond the first mismatch in each trace are evidence.
    """
    if type(attempts) is not tuple or not 2 <= len(attempts) <= 8:
        raise ValueError("expected two to eight runs")
    for row in (original,target,*attempts):
        if type(row) is not tuple or not 1<=len(row)<=32 or any(
                type(v) is not int or not 0<=v<2**32 for v in row):
            raise ValueError("invalid token trace")

    def first(row):
        return next((j for j,(x,y) in enumerate(zip(row,target)) if x!=y),None)

    start = first(original)
    if start is None:
        raise ValueError("missing initial divergence")
    later = first(attempts[0])
    if later is None or later<=start or any(first(row)!=later for row in attempts[1:]):
        return (start,)
    return start,later
