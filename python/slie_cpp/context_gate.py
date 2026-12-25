"""Experimental offline routing between a specific parent and a private output adapter."""
from dataclasses import dataclass, field
from itertools import islice
from math import dist, hypot, isfinite
import re


def _unit(values, width=None):
    row = tuple(islice(values, 8193))
    if (not 1 <= len(row) <= 8192 or (width is not None and len(row) != width)
            or any(type(x) not in (float, int) or not isfinite(x) for x in row)):
        raise ValueError("invalid context feature")
    length = hypot(*row)
    if not isfinite(length) or length < 1e-12:
        raise ValueError("invalid feature norm")
    return tuple(x/length for x in row)


def _batch(rows, limit, width=None):
    result = []
    for row in rows:
        if len(result) == limit:
            raise ValueError("context calibration limit")
        result.append(_unit(row, width))
        width = len(result[-1])
    if not result:
        raise ValueError("empty context calibration")
    return result


@dataclass(frozen=True, slots=True)
class ContextGate:
    """Select only within a fixed fraction of the nearest counterexample distance.

    Source identity is supplied by the trusted evaluator. Neither a match nor
    a feature vector grants permission to collect, train or publish anything.
    """
    model: str
    parent: str
    child: str
    scope: str
    view: str
    _centers: tuple = field(repr=False)
    _radii: tuple = field(repr=False)

    @classmethod
    def calibrate(cls, positives, negatives, *, model, parent, child, scope, view, fraction=0.5):
        if (any(type(x) is not str or not re.fullmatch("[a-f0-9]{64}",x) for x in (model,parent,child))
                or parent == child or type(scope) is not str or not 1 <= len(scope) <= 256
                or view not in ("prompt", "space") or type(fraction) not in (float,int)
                or not 0 < fraction <= 1):
            raise ValueError("invalid context binding")
        centers = _batch(positives, 64)
        controls = _batch(negatives, 256, len(centers[0]))
        radii = tuple(fraction*min(dist(p,n) for n in controls) for p in centers)
        if any(r < 1e-8 for r in radii):
            raise ValueError("indistinguishable positive and negative features")
        return cls(model,parent,child,scope,view,tuple(centers),radii)

    def accepts(self, features, *, model, parent, child, scope, view):
        if (model,parent,child,scope,view) != (self.model,self.parent,self.child,self.scope,self.view):
            return False
        point = _unit(features, len(self._centers[0]))
        return any(dist(point,p) < r for p,r in zip(self._centers,self._radii,strict=True))
