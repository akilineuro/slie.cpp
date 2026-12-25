"""Separate complete lines from numeric prefixes. Only complete lines count as passes."""
from pathlib import Path
import json
import re
import sys
import replay_blind as trial
from replay_blind import check, SEEDS, ARMS
from audit_replay_confirmation import verify
from audit_paired_constants import compare


def verdict(prompt,number,text):
    key,=[k for k in trial.KEYS if k in prompt.split("def ",1)[1]]
    complete=verify(prompt,text,key,number)
    # A delimiter within the budget is necessary to disambiguate longer numbers.
    start=re.match(r"^[ \t]+([0-9]+)(?=[ \t\r\n#])",text)
    prefix=bool(start and start[1]==str(number))
    check(not complete or prefix,"inconsistent prefix")
    return complete,prefix


def audit(root,alternate,out):
    spec=trial.plan(root,alternate)
    check(json.loads((out/"plan.json").read_text())==json.loads(json.dumps(spec)),"source drift")
    for seed in SEEDS:
        data=json.loads((out/f"{seed}.json").read_text())
        check(set(data)==set(ARMS),"missing conditions")
        for arm in ARMS:
            results=[verdict(q,n,text) for (q,n),text in zip(spec["tasks"],data[arm],strict=True)]
            exact,prefix=zip(*results)
            if arm=="parent":
                parent=exact
            print(seed,arm,"lines",sum(exact),"gains losses",compare(parent,exact),
                  "prefixes",sum(prefix),"new wording",sum(v for j,v in enumerate(exact) if j%4>=2))


if __name__=="__main__":
    audit(*map(Path,sys.argv[1:]))
