"""Strict score for the first complete return line. Never execute model output."""
from pathlib import Path
import json
import re
import sys

from constant_returns import KEYS, PAIRS, ARMS, cases, missing, check, plan, c
from audit_paired_constants import compare


def line_kind(answer, key, value):
    first, newline, _ = answer.partition("\n")
    if not newline:
        return "unfinished"
    atom = first.strip(" \t")
    if atom == key:
        return "reference"
    if re.fullmatch(r"0|[1-9][0-9]{0,9}", atom):
        return "literal" if int(atom) == value else "wrong"
    return "other"


def score(data, pair):
    values = dict(zip(KEYS, pair))
    prose, functional, exact = [], [], []
    wrong = unsupported = 0
    for (key, j, _), text in zip(cases(pair), data["answers"], strict=True):
        if j < 2:
            prose.append(c.parse_number(text) == values[key])
            continue
        kind = line_kind(text, key, values[key])
        functional.append(kind in ("reference", "literal"))
        if j >= 4:
            exact.append(kind == "literal")
        wrong += kind == "wrong"
        unsupported += kind in ("unfinished", "other")
    check(len(data["absent"]) == len(missing(pair)), "missing negative control")
    invented = sum(c.parse_number(x) is not None for x in data["absent"])
    return dict(prose=prose, functional=functional, literal=exact), dict(
        unsupported=unsupported, wrong_literals=wrong, unsupported_claims=invented)


def audit(prior, out):
    check(json.loads((out/"plan.json").read_text()) == json.loads(json.dumps(plan(prior))), "plan changed")
    totals = {arm:{} for arm in ARMS}
    for i,pair in enumerate(PAIRS):
        row = json.loads((out/f"{i}.json").read_text())
        check(set(row) == set(ARMS), "missing arm")
        for arm in ARMS:
            hits, errors = score(row[arm], pair)
            for name, flags in hits.items():
                totals[arm].setdefault(name, []).extend(flags)
            for name, count in errors.items():
                totals[arm][name] = totals[arm].get(name, 0) + count
    for arm, scores in totals.items():
        print(arm, {k:(sum(v), len(v), compare(totals["base"][k],v)) if isinstance(v,list)
                    else v for k,v in scores.items()})


if __name__ == "__main__":
    audit(*map(Path, sys.argv[1:]))
