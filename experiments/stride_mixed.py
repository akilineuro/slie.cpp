"""Additional retention bank after zero baseline passes in the first retry trial."""
from contextlib import ExitStack
from unittest.mock import patch
import sys
import json
from pathlib import Path
import stride_retry as trial
import audit_stride_retry as audit

FIRST = Path("runs/stride-retry-01")
original = trial.plan


def tasks():
    for step in (1,2,4,5,6,7):
        for mode,description in [
            ("head","Take the first {k} items."),
            ("tail","Take the final {k} items."),
            ("drop","Discard the first {k} items."),
            ("clip","Discard the final {k} items.")]:
            for left,right in (("values","limit"),("arr","k")):
                text = description.format(k=right)
                if step>1:
                    ordinal = {2:"second",4:"fourth",5:"fifth",6:"sixth",7:"seventh"}[step]
                    text += f" Keep every {ordinal} item of the result starting with the first."
                text += f" Use list slicing on {left}. 0 <= {right} <= len({left})."
                for style in ('"""{}"""','# {}'):
                    yield mode,step,left,right,f"def extract({left}, {right}):\n    {style.format(text)}\n    return"


def plan():
    spec = original()
    old = trial.r.read(FIRST/"plan.json")
    trial.check(not {t[-1] for t in spec["tasks"]}&{t[-1] for t in old["tasks"]},"overlap")
    for path in (__file__,FIRST/"plan.json",audit.__file__):
        spec["inputs"][str(path)] = trial.r.t.digest(path)
    spec["criterion"] += ", at least one correct base response and one child regression"
    return spec


def main(out,generate):
    trial.check(trial.r.read(FIRST/"plan.json")==original(),"prior trial changed")
    with ExitStack() as stack:
        for module in (trial,audit):
            stack.enter_context(patch.object(module,"tasks",tasks))
            stack.enter_context(patch.object(module,"plan",plan))
        if generate:
            trial.collect(out)
        audit.audit(out)


if __name__=="__main__":
    trial.check(sys.argv[1] in ("run","audit"),"mode")
    main(Path(sys.argv[2]),sys.argv[1]=="run")
