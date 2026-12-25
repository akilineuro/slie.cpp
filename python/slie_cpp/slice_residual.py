"""Classify a trusted synthetic repair against a fresh first-line completion."""
from .slice_checks import verify


def classify(left, right, current, repair, primary, independent):
    """Return keep, train or abstain. Never train on an unsupported completion.

    The caller owns both specifications and the training authorization.
    A train decision applies only to the supplied complete single line.
    """
    if not callable(primary) or not callable(independent) or primary is independent:
        raise ValueError("supply two specifications")
    def status(line):
        a = verify(left,right,line,primary,limit=64)
        b = verify(left,right,line,independent,limit=64)
        if a != b:
            raise ValueError("inconsistent specifications")
        return a.status
    result = status(current)
    if result=="pass":
        return "keep"
    if (result!="wrong" or type(repair) is not bytes or len(repair)>4096
            or not repair.endswith(b"\n") or repair.count(b"\n")!=1):
        return "abstain"
    return "train" if status(repair)=="pass" else "abstain"
