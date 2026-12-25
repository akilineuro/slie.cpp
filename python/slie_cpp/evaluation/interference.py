"""Offline paired-logit diagnostics. The observer keeps only aggregate shift statistics."""

import math
from dataclasses import dataclass
from statistics import fmean


def finite(*values):
    if not all(type(v) in (int, float) and math.isfinite(v) for v in values):
        raise ValueError("invalid logit margin")


@dataclass(slots=True)
class Shift:
    count: int = 0
    mean: float = 0.0
    squared: float = 0.0

    def observe(self, before, after):
        finite(before, after)
        difference = after - before
        delta = difference - self.mean
        mean = self.mean + delta / (self.count + 1)
        squared = self.squared + delta * (difference - mean)
        finite(mean, squared)
        self.count += 1
        self.mean = mean
        self.squared = squared

    def summary(self):
        if not self.count:
            raise ValueError("empty calibration")
        return {
            "count": self.count,
            "mean": self.mean,
            "sd": math.sqrt(self.squared / self.count),
        }


def contrast(gaps):
    """Each pair expects the first watched token then the second watched token."""
    if not gaps or len(gaps) % 2:
        raise ValueError("incomplete contrast set")
    finite(*gaps)
    centers = []
    separations = []
    for left, right in zip(gaps[::2], gaps[1::2], strict=True):
        centers.append((left + right) / 2)
        separations.append((left - right) / 2)
    return {
        "pairs": len(centers),
        "center": fmean(centers),
        "separation": fmean(separations),
        "ordered": sum(d > 0 for d in separations),
        "straddling": sum(
            d > abs(c) for c, d in zip(centers, separations, strict=True)
        ),
    }


def explain(before, after):
    """Attribute two-token sign losses using the two possible one-component swaps."""
    initial = contrast(before)
    final = contrast(after)
    losses = {"center": 0, "separation": 0, "either": 0, "joint": 0}
    for i, (x, y) in enumerate(zip(before, after, strict=True)):
        sign = 1 if i % 2 == 0 else -1
        if x * sign <= 0 or y * sign > 0:
            continue
        j = i ^ 1
        center_only = (y + after[j] + x - before[j]) / 2
        separation_only = (x + before[j] + y - after[j]) / 2
        cause = {
            (True, False): "center",
            (False, True): "separation",
            (True, True): "either",
            (False, False): "joint",
        }
        losses[cause[center_only * sign <= 0, separation_only * sign <= 0]] += 1
    return {"before": initial, "after": final, "losses": losses}


def at_risk(parent_gap, first_token_won, shift):
    """Predict reversal of a prior two-token decision without using the new logits."""
    finite(parent_gap, shift)
    if type(first_token_won) is not bool:
        raise ValueError("expected a binary choice")
    sign = 1 if first_token_won else -1
    if sign * parent_gap < 0:
        raise ValueError("invalid parent decision")
    return sign * (parent_gap + shift) < 0


def forecast(before, actual, targets, watch, shift):
    """Use only the old signed margin and a shift from a disjoint panel for prediction."""
    if not before or len(watch) != 2 or watch[0] == watch[1]:
        raise ValueError("invalid forecast")
    finite(shift)
    result = {"tp": 0, "fp": 0, "fn": 0, "tn": 0, "other_losses": 0}
    for old, new, target in zip(before, actual, targets, strict=True):
        if target not in watch:
            raise ValueError("unknown target")
        gap = old["gap"]
        finite(gap)
        if old["top"] != target:
            continue
        prediction = at_risk(gap, target == watch[0], shift)
        loss = new["top"] != target
        result[
            {
                (True, True): "tp",
                (True, False): "fp",
                (False, True): "fn",
                (False, False): "tn",
            }[prediction, loss]
        ] += 1
        result["other_losses"] += new["top"] not in watch
    return result


def projection_pair(candidates, mask):
    """Map selected tensors to graph roles without assuming names or block IDs."""
    result = {}
    for k in mask:
        family = candidates.get(k)
        if family not in ("attn", "ffn") or family in result:
            raise ValueError("expected one eligible matrix per family")
        result[family] = k
    if len(result) != 2:
        raise ValueError("incomplete selection")
    return result


def paired_effect(before, first, second, both):
    """Classify a grade change under two component swaps, in a fixed context."""
    if any(type(value) is not bool for value in (before, first, second, both)):
        raise ValueError("expected four boolean grades")
    if before == both:
        return "unchanged" if first == second == before else "cancelled"
    return {
        (True, False): "first",
        (False, True): "second",
        (True, True): "either",
        (False, False): "combined",
    }[first == both, second == both]


def margin_effect(before, first, second, both):
    """Decompose one fixed target-minus-rival logit gap across four executions."""
    finite(before, first, second, both)
    left = first - before
    right = second - before
    additive = before + left + right
    interaction = both - additive
    finite(left, right, additive, interaction)
    return {
        "before": before,
        "first_delta": left,
        "second_delta": right,
        "additive": additive,
        "interaction": interaction,
        "after": both,
    }
