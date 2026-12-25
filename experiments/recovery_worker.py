"""Frozen key/value binding experiment on synthetic records only."""
from pathlib import Path
import sys

from experiments.guard_comparison import run, setup as prepare, sha
from experiments.joint_worker import planning_examples


def examples():
    def pair(names, codes, queries, indirect=False):
        mapping = dict(zip(names, codes, strict=True))
        if len(mapping) != len(names) or len(set(codes)) != len(names):
            raise ValueError("ambiguous mapping")
        expr = f"dict(zip({names!r}, {codes!r}))"
        result = []
        for query in queries:
            answer = codes[names.index(query)]
            if mapping[query] != answer:
                raise ValueError("lookup mismatch")
            source = (f">>> table = {expr}\n>>> print(table.get({query!r}))\n"
                      if indirect else f">>> print({expr}[{query!r}])\n")
            result.append((source, str(answer)))
        return result

    train = pair(["acorn","lime","flax","dune"], [2,7,5,4], ["lime","dune"])
    held = pair(["fern","pebble","sage","tide"], [4,6,7,2], ["fern","sage"])
    held += pair(["dune","lime","flax","acorn"], [7,4,2,5], ["dune","lime"], True)
    held += pair(["lake","plum","teal","gold"], [3,8,1,6], ["teal","plum"], True)
    planning, retention = planning_examples(
        ((58,94),(93,42),(32,71),(84,49),(77,24),(35,86)), 67)
    return train, held, planning, retention


def setup(source=Path("python/slie_cpp")):
    spec, panel, independent, cal, prefixes = prepare(examples)
    spec.update(arms=["complete"], cpu_fit=True, training_deadline=1800,
                guards=[(">>> print(9)\n9\n>>> print(3)\n","3")],
                sources={name: sha(source / name)
                         for name in ("internal_debug.py","planner.py","step_rejection.py")},
                rule="Single CPU fit on synthetic associations. Require exact repairs and all "
                     "unseen, remapped and new-code answers in both contexts, zero individual "
                     "prior losses and every worker gate. No release, retries or tuning.")
    return spec, panel, independent, cal, prefixes


if __name__ == "__main__":
    run(Path(sys.argv[1]), setup)
