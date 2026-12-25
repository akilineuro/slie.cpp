"""Offline verification of a minimum-margin strength search over training decisions."""
from dataclasses import dataclass
import math


@dataclass(frozen=True, slots=True)
class MarginChoice:
    per_mille: int
    minimum: float
    previous: float | None
    decisions: int


def verify_search(grid, floor, decisions, observations):
    """Check an ordered grid or prefix ending at its first qualifying point.

    Each observation is a pair of integer strength and margins in a fixed order.
    The caller verifies decision identity, scores and adapter lineage. No
    monotonicity assumption or extrapolation is used. A complete grid without
    a qualifying point returns None. A truncated inconclusive search is invalid.
    """
    def finite(x):
        return type(x) is int or (type(x) is float and math.isfinite(x))

    if (type(grid) not in (tuple,list) or not 1<=len(grid)<=1000 or
            any(type(v) is not int or not 1<=v<=1000 for v in grid) or
            any(x>=y for x,y in zip(grid,grid[1:])) or not finite(floor) or floor<=0 or
            type(decisions) is not int or not 1<=decisions<=65536):
        raise ValueError("invalid margin search plan")
    chosen = None
    previous = None
    count = 0
    for strength,values in observations:
        if count>=len(grid) or type(strength) is not int or strength!=grid[count]:
            raise ValueError("out-of-order strength")
        if type(values) not in (tuple,list) or len(values)!=decisions or not all(map(finite,values)):
            raise ValueError("invalid decision margins")
        minimum = min(values)
        if chosen is None and minimum>=floor:
            chosen = MarginChoice(strength,minimum,previous,decisions)
        previous = minimum
        count += 1
    if count!=len(grid) and (chosen is None or grid[count-1]!=chosen.per_mille):
        raise ValueError("incomplete search")
    return chosen
