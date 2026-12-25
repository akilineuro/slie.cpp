"""Interpret bounded host checker results as vetoes on proposed training repairs."""

from dataclasses import dataclass

from .constant_boolean import BooleanVerdict
from .bit_witness import Verdict as BitVerdict
from .slice_checks import Verdict as SliceVerdict


@dataclass(frozen=True)
class IntegerVerdict:
    expected: int
    observed: int


def classify(verdict):
    """Return an exclusion reason, or None for an explicit counterexample.

    Only trusted local checkers produce these objects. They do not grant consent,
    prove the canonical answer or authorize collection on their own.
    """
    if type(verdict) is BooleanVerdict:
        if type(verdict.expected) is not bool or type(verdict.observed) is not bool:
            return "unproven"
        return "equivalent" if verdict.expected == verdict.observed else None
    if type(verdict) is IntegerVerdict:
        if (
            type(verdict.expected) is int
            and 0 <= verdict.expected < 2**31
            and type(verdict.observed) is int
            and 0 <= verdict.observed < 10**10
        ):
            return "equivalent" if verdict.expected == verdict.observed else None
        return "unproven"
    if type(verdict) is BitVerdict:
        if verdict.status == "equivalent" and verdict.witness is None:
            return "equivalent"
        if verdict.status == "wrong" and type(verdict.witness) is tuple:
            w = verdict.witness
            if (
                len(w) == 4
                and all(type(v) is int for v in w)
                and min(w[:2]) >= 0
                and w[2] != w[3]
            ):
                return None
    if type(verdict) is SliceVerdict:
        if verdict.status == "pass" and verdict.witness is None:
            return "domain_pass"
        if verdict.status == "wrong" and type(verdict.witness) is tuple:
            w = verdict.witness
            if (
                len(w) == 4
                and type(w[0]) is int
                and type(w[1]) is int
                and 0 <= w[1] <= w[0] <= 64
                and type(w[2]) is tuple
                and (w[3] is None or type(w[3]) is tuple)
                and all(
                    type(i) is int and 0 <= i < w[0]
                    for seq in w[2:]
                    if seq is not None
                    for i in seq
                )
                and w[2] != w[3]
            ):
                return None
    return "unproven"
