"""Locate first changed token and repeated tails in verified retention failures."""
import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from experiments.vocabulary_eval import ARMS, BACKENDS, SPLITS, evaluation, exp, judge, read
from experiments.wording_eval import status


def divergence(base, child):
    """Compare emitted ID and bytes, excluding the transport finish reason."""
    i = 0
    while i < min(len(base), len(child)) and base[i][:2] == child[i][:2]:
        i += 1
    if i == len(base) == len(child):
        return dict(index=None, reason="termination")
    end = i
    while end < len(child) and child[end][:2] == child[i][:2]:
        end += 1
    return dict(index=i, frozen=base[i][:2] if i<len(base) else None,
                candidate=child[i][:2] if i<len(child) else None, run=end-i,
                repeated_to_end=end-i>=2 and end==len(child))


def analyze(source, out, model):
    if judge(source, out, model) != read(out, "results"):
        raise ValueError("evaluation has changed")
    losses = []
    for backend in BACKENDS:
        for split in SPLITS:
            arms = {a: read(out, f"{backend}-{a}-{split}")["entries"] for a in ARMS}
            for family, tasks in evaluation(split).items():
                base = arms["base"][family]
                for task in tasks:
                    name = task.name
                    if not base["rows"][name]["ok"]:
                        continue
                    for arm in ARMS[1:]:
                        child = arms[arm][family]
                        row = child["rows"][name]
                        if row["ok"]:
                            continue
                        difference = divergence(base["traces"][name], child["traces"][name])
                        losses.append(dict(backend=backend, split=split, family=family, name=name,
                                           arm=arm, status=status(task,row)["status"],
                                           capped=not row["ended"] and row["tokens"]==exp.LIMIT,
                                           **difference))
    return dict(losses=losses, release=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source",type=Path)
    parser.add_argument("out",type=Path)
    parser.add_argument("--model",type=Path,default=Path("models/qwen.gguf"))
    parser.add_argument("--audit",action="store_true")
    args = parser.parse_args()
    report = analyze(args.source,args.out,args.model)
    if args.audit:
        if report != read(args.out,"losses"):
            raise ValueError("loss analysis changed")
    else:
        exp.save(args.out/"losses.json",report)
    print(len(report["losses"]), "lost successes")
