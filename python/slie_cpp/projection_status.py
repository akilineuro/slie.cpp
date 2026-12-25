"""Fixed shared trainer exit reasons. Never propagate arbitrary child text."""

from .training_scratch import NO_IMPROVEMENT

REASONS = {
    NO_IMPROVEMENT: "infeasible shared edit",
    43: "unusable inequality",
    44: "nonfinite normalized system",
    45: "singular active solve",
    46: "nonfinite active solve",
    47: "incompatible active inequalities",
    48: "invalid dual slack",
    49: "failed projection certificate",
    50: "unresolved active constraint",
    51: "active projection did not converge",
    52: "empty or nonfinite internal step",
    53: "stored step misses protected span or constraints",
    55: "missing independent protection",
    54: "rounded update exceeds protected input tolerance",
}


def rejection_code(error):
    return next(
        (code for code, reason in REASONS.items() if error.args == (reason,)),
        NO_IMPROVEMENT,
    )
