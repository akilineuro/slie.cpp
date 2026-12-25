"""Grade synthetic streams locally. No execution of model-generated text."""

import operator
import re
import sys
from collections import Counter
from pathlib import Path

from slie_cpp.evaluation.checkpoint import canonical
from slie_cpp.evaluation.engine import sha
from slie_cpp.evaluation.verified_changes import LineEvidence, classify

from experiments.change_capture import cases
from experiments.domain_attribution_report import read

PIN = "65f4261b0b7a483730c5c6c79ead4715afc70557abf86ba58c2ed09a9bac935c"
PREVIOUS = Path("runs/conflict-04/native")


def evidence(prompt, skill, key):
    if skill == "format":
        word = prompt.split("letters of ")[1].split(" in reverse")[0]
        checked = "".join(word[i] for i in range(len(word) - 1, -1, -1))
    elif skill == "python":
        operators = {
            "&": operator.and_,
            "|": operator.or_,
            "^": operator.xor,
            ">>": operator.rshift,
            "<<": operator.lshift,
        }
        left, op, right = re.fullmatch(
            r">>> print\(([0-9]+) ([&|^]|>>|<<) ([0-9]+)\)", prompt.splitlines()[-1]
        ).groups()
        checked = str(operators[op](int(left), int(right)))
    elif skill == "uppercase":
        checked = prompt.splitlines()[-1].split()[0].upper()
    else:
        return LineEvidence(None, None, skill == "facts")
    return LineEvidence(key.encode(), checked.encode(), True)


def unpack(row):
    ids, pieces, finish, stopped = row
    return tuple(ids), tuple(bytes.fromhex(x) for x in pieces), finish, stopped


def report(root):
    if sha(root / "manifest.json") != PIN:
        raise ValueError("changed tasks")
    manifest = read(root / "manifest.json")
    prior = read(PREVIOUS / "observed.json")
    prediction = read(PREVIOUS / "prediction.json")
    result = {"manifest": PIN, "files": {}}
    for tag, expected in zip(("planning", "fresh"), cases(), strict=True):
        spec = manifest[tag]
        if canonical(expected) != canonical(spec["rows"]):
            raise ValueError("answer key drift")
        data = []
        for model in ("original", "edited"):
            path = root / f"{model}-{tag}.json"
            result["files"][path.name] = sha(path)
            batch = read(path)
            if batch["manifest"] != PIN or batch["model"] != manifest[model]:
                raise ValueError("capture drift")
            data.append(batch["streams"])
        result[tag] = {}
        for mode in ("plain", "cached"):
            totals = Counter()
            changed = Counter()
            rows = []
            for i, ((prompt, skill, key), a, b) in enumerate(
                zip(expected, data[0][mode], data[1][mode], strict=True)
            ):
                grade = classify(
                    unpack(a),
                    unpack(b),
                    evidence(prompt, skill, key),
                    limit=spec["limit"],
                )
                label = grade["reason"] or grade["outcome"]
                totals[label] += 1
                if grade["position"] is not None:
                    changed[label] += 1
                rows.append({"index": i, "skill": skill, **grade})
            if tag == "planning":
                for reference in (prior[mode], prediction["modes"][mode]):
                    if [r["position"] for r in rows] != reference["positions"]:
                        raise ValueError("divergence drift")
                for batch, reference in zip(
                    data, (prediction["modes"][mode], prior[mode]), strict=True
                ):
                    if [
                        i for i, row in enumerate(batch[mode]) if not row[-1]
                    ] != reference["unfinished"]:
                        raise ValueError("termination drift")
            result[tag][mode] = {"counts": totals, "changed": changed, "rows": rows}
    return result


if __name__ == "__main__":
    print(canonical(report(Path(sys.argv[1]))).decode())
