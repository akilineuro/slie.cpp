"""Recompute per-revision scores from the constant trial's synthetic completions."""
import json
import math
import re
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from experiments.constant_trial import BASE, VALUES, TRAIN, HELD, NAME, evaluate, parse_number
from experiments.constant_transfer import CONFIRM, examples


def classify(record, value, previous):
    result = evaluate(record["answers"], value, previous)
    if any(record[key] != result[key] for key in result):
        raise ValueError("trace score mismatch")
    values = [parse_number(x) for x in record["answers"][len(TRAIN):len(TRAIN)+len(HELD)]]
    result["wrong_number"] = sum(v is not None and v != value for v in values)
    result["no_number"] = values.count(None)
    return result


def transfer_audit(rows, original):
    audit(original)
    if len(rows) != 1+2*(len(VALUES)+len(CONFIRM)):
        raise ValueError("missing transfer records")
    fit = rows[0]["fit"]
    if (fit["parent_id"] != BASE or int(fit["examples"]) != len(examples())
            or not 0 <= float(fit["training_nll"]) < float(fit["initial_nll"]) < math.inf):
        raise ValueError("invalid transfer fit")
    totals = {}
    it = iter(rows[1:])
    for bank, cases in (("development", tuple((NAME, v) for v in VALUES)), ("confirmation", CONFIRM)):
        previous = []
        for i, (key, value) in enumerate(cases):
            for condition in ("retrieval", "transfer"):
                row = next(it)
                if (row["bank"], row["condition"], row["name"], row["value"]) != (bank, condition, key, value):
                    raise ValueError("mismatched comparison")
                result = classify(row, value, previous)
                if condition == "retrieval":
                    if bank == "development" and row["answers"] != original[i]["results"]["retrieval"]["answers"]:
                        raise ValueError("retrieval reference drift")
                    baseline = result["controls"]
                total = totals.setdefault(bank+"_"+condition, dict(held=0, stale=0, wrong_number=0,
                                                                  no_number=0, controls=0, lost=0))
                for field in ("held", "stale", "wrong_number", "no_number"):
                    total[field] += result[field]
                total["controls"] += sum(result["controls"])
                total["lost"] += sum(old and not new for old, new in zip(baseline, result["controls"]))
            previous.append(value)
    return totals


def audit(rows):
    if len(rows) != len(VALUES):
        raise ValueError("incomplete trial")
    totals = {}
    previous = BASE
    last = None
    for i, (value, row) in enumerate(zip(VALUES, rows)):
        fit = row["fit"]
        if (row["value"] != value or row["revision"] != i+1 or fit["parent_id"] != previous
                or not re.fullmatch("[0-9a-f]{64}", fit["adapter_id"])
                or fit["adapter_id"] in (previous, BASE) or int(fit["examples"]) != 2
                or not 0 <= float(fit["training_nll"]) < float(fit["initial_nll"]) < math.inf):
            raise ValueError("invalid training history")
        previous = fit["adapter_id"]
        if any(row["stats"][key] for key in ("active", "queued", "reserved")):
            raise ValueError("unfinished requests")
        conditions = row["results"]
        expected = {"frozen", "trained", "retrieval", "combined"}
        if i:
            expected.update(("prior", "prior_retrieval"))
        if set(conditions) != expected:
            raise ValueError("missing or unexpected condition")
        if last and (conditions["prior"]["answers"] != last["trained"]["answers"]
                     or conditions["frozen"]["answers"] != last["frozen"]["answers"]):
            raise ValueError("unchanged model drift")
        last = conditions
        for name, record in conditions.items():
            result = classify(record, value, VALUES[:i])
            if not math.isfinite(record["seconds"]) or record["seconds"] <= 0:
                raise ValueError("invalid duration")
            summary = totals.setdefault(name, dict(rounds=0, train=0, held=0, stale=0, wrong_number=0, no_number=0,
                                                   controls=0, lost=0, seconds=0.0))
            summary["rounds"] += 1
            for key in ("train", "held", "stale", "wrong_number", "no_number"):
                summary[key] += result[key]
            summary["seconds"] += record["seconds"]
            summary["controls"] += sum(result["controls"])
            summary["lost"] += sum(old and not new for old, new in zip(
                conditions["frozen"]["controls"], result["controls"]))
    return totals


if __name__ == "__main__":
    rows = [json.loads(line) for line in Path(sys.argv[1]).read_text().splitlines()]
    print(json.dumps(audit(rows), indent=2))
    if len(sys.argv) == 3:
        transfer = [json.loads(line) for line in Path(sys.argv[2]).read_text().splitlines()]
        print(json.dumps(transfer_audit(transfer, rows), indent=2))
