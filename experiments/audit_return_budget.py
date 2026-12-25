"""Check whether trailing Python comments and decode length explain measured losses."""
from collections import Counter
import json
from pathlib import Path
import sys
import return_budget as b
from return_budget import r, PAIRS, ARMS, check
from audit_constant_returns import line_kind, compare


def classify(text, key, value, comments):
    head, newline, _ = text.partition("\n")
    if not newline:
        return "unfinished"
    if not head.startswith((" ", "\t")) or not head.isascii() or any(ord(c) < 32 and c != "\t" for c in head):
        return "other"
    if comments:
        head = head.partition("#")[0]
    return line_kind(head+"\n", key, value)


def decode(pieces, expected):
    check(1 <= len(pieces) <= 32, "invalid token count")
    raw = [bytes.fromhex(piece) for piece in pieces]
    short = b"".join(raw[:8]).decode(errors="replace")
    check(short == expected, "eight-token prefix changed")
    return short, b"".join(raw).decode(errors="replace")


def audit(prior, short, out):
    check(json.loads((out/"plan.json").read_text()) == json.loads(json.dumps(b.plan(prior,short))),
          "plan mismatch")
    flags = {}
    counts = {}
    for i,pair in enumerate(PAIRS):
        cases = list(r.cases(pair))
        previous = json.loads((short/f"{i}.json").read_text())
        current = json.loads((out/f"{i}.json").read_text())
        check(set(current)==set(ARMS), "arms changed")
        for arm in ARMS:
            rows = [(key,j,answer) for (key,j,_),answer in
                    zip(cases, previous[arm]["answers"], strict=True) if j>=2]
            for (key,j,answer),pieces in zip(rows,current[arm],strict=True):
                values = dict(zip(r.KEYS,pair))
                for budget,text in zip((8,32),decode(pieces,answer)):
                    for comments in (False,True):
                        kind = classify(text,key,values[key],comments)
                        group = (budget,comments,arm)
                        counts.setdefault(group,Counter())[kind] += 1
                        counts[group]["requested_literal"] += j>=4 and kind=="literal"
                        flags.setdefault(group,[]).append(kind in ("literal","reference"))
    for (budget,comments,arm),hits in flags.items():
        print(budget,comments,arm,sum(hits),compare(flags[budget,comments,"base"],hits),
              dict(counts[budget,comments,arm]))


if __name__ == "__main__":
    audit(*map(Path, sys.argv[1:]))
