"""Rescore paired constant completions and check control regressions."""
import json
import math
from pathlib import Path
import sys

import paired_constants as trial
from paired_constants import check, c, NAMES, PAIRS, CODE, ARMS, bit_witness


def scores(texts, pair):
    values = dict(zip(NAMES, pair))
    correct, wrong, blank, other, initial, first = [], 0, 0, 0, 0, 0
    for (order, key, _), answer in zip(trial.prompts(), texts, strict=True):
        actual = c.parse_number(answer)
        success = actual == values[key]
        correct.append(success)
        first += success and order[0] == key
        if not success:
            blank += actual is None
            wrong += actual is not None
            other += actual in pair
            initial += actual == PAIRS[0][NAMES.index(key)]
    return correct, dict(hits=sum(correct), wrong=wrong, incomplete=blank, other=other,
                         initial=initial, first=first, last=sum(correct)-first)


def controls(texts):
    code = [bit_witness.check(task, raw.encode()).status == "equivalent"
            for task, raw in zip(CODE, texts[:len(CODE)], strict=True)]
    numbers = [c.parse_number(text) == expected for text, expected in
               zip(texts[len(CODE):], (811, 452, 376, 923), strict=True)]
    return code, numbers


def compare(before, after):
    pairs = list(zip(before, after, strict=True))
    return [sum(not a and b for a, b in pairs), sum(a and not b for a, b in pairs)]


def audit(fits, rows):
    parent = c.BASE
    for report, examples in zip(fits, trial.lessons(), strict=True):
        check(report["parent_id"] == parent and len(report["adapter_id"]) == 64
              and report["adapter_id"] != parent and int(report["examples"]) == len(examples)
              and int(report["steps"]) == 20 and
              0 <= float(report["training_nll"]) < float(report["initial_nll"]) < math.inf,
              "invalid fit")
        parent = report["adapter_id"]
    summary = []
    for i, (pair, row) in enumerate(zip(PAIRS, rows, strict=True)):
        check(row["facts"] == [[k, i+1, v] for k, v in zip(NAMES, pair)], "wrong facts")
        check(row["active"] == c.BASE and row["drain"] == dict(active=0, queued=0, reserved=0, resident=0),
              "version or drain")
        results = row["results"]
        check(set(results) == set(ARMS) and row["route"] == results["base"]["context"], "route mismatch")
        baseline, _ = scores(row["route"], pair)
        code0, numbers0 = controls(results["base"]["controls"])
        for arm in ARMS:
            data = results[arm]
            initial = rows[0]["results"][arm]
            check(len(data["bare"]) == 12 and data["bare"] == initial["bare"] and
                  data["controls"] == initial["controls"], "unstable control")
            if i == len(PAIRS)-1:
                check(data["context"] == initial["context"], "restored context drift")
            correct, totals = scores(data["context"], pair)
            code, numbers = controls(data["controls"])
            bare = sum(c.parse_number(text) == pair[j//len(c.HELD)] for j, text in enumerate(data["bare"]))
            summary.append(dict(revision=i+1, arm=arm, **totals, gains_losses=compare(baseline, correct),
                                bare=bare, code=sum(code), code_changes=compare(code0, code),
                                constants=sum(numbers), constant_changes=compare(numbers0, numbers)))
    return summary


def load(out):
    read = lambda name: json.loads((out/f"{name}.json").read_text())
    check(read("plan") == json.loads(json.dumps(trial.plan())), "changed inputs")
    return audit(read("fits"), [read(i) for i in range(len(PAIRS))])


if __name__ == "__main__":
    for record in load(Path(sys.argv[1])):
        print(json.dumps(record))
