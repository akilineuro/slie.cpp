"""Single frozen offline attempt with late confidence restoration."""
from pathlib import Path
from experiments.guard_comparison import run, setup as prepare


def examples(*, cpu_trial=False):
    def pair(words, keys, variable=False):
        result = []
        for word in keys:
            position = words.index(word)
            if [i for i,w in enumerate(words) if w == word] != [position]:
                raise ValueError("ambiguous index")
            code = (f">>> items = {words!r}\n>>> print(items.index({word!r}))\n" if variable
                    else f">>> print({words!r}.index({word!r}))\n")
            result.append((code,str(position)))
        return result

    if cpu_trial:
        training = pair(["ink","pen","pad","box"],["pen","box"])
        transfer = pair(["tea","milk","jam","oil"],["oil","milk"])
        transfer += pair(["pen","pear","box","plum"],["pear","plum"],True)
        transfer += pair(["bird","pond","swan","reed"],["swan","bird"],True)
        values = ((52,89),(97,48),(36,74),(83,41),(69,26),(45,78))
        demonstration = 61
    else:
        training = pair(["fog","dew","sun","sky"], ["dew","sky"])
        transfer = pair(["oak","elm","fig","ash"], ["ash","elm"])
        transfer += pair(["sky","wave","dew","sand"],["wave","sand"],True)
        values = ((54,87),(95,46),(37,72),(82,49),(68,29),(43,76))
        demonstration = 57
    return training, transfer, *planning_examples(values, demonstration)


def planning_examples(values, demonstration):
    planning, retention = [], []
    for i,(a,b) in enumerate(values):
        for domain, expr, result, key in (
            ("minimum",f"min({a}, {b})",min(a,b),sorted((a,b))[0]),
            ("maximum",f"max({a}, {b})",max(a,b),sorted((a,b))[-1]),
            ("lookup",f"[{a}, {b}][{i%2}]",[a,b][i%2],b if i%2 else a)):
            if result != key:
                raise ValueError("key mismatch")
            prompt = f">>> print({demonstration})\n{demonstration}\n>>> print({expr})\n"
            if i < 4:
                planning.append((domain,prompt,str(key)))
            else:
                retention.append(("python",prompt,str(key)))
    return planning, retention


def setup():
    spec,panel,independent,cal,prefixes = prepare(examples)
    spec.update(arms=["complete"], guards=[(">>> print(6)\n6\n>>> print(2)\n","2")],
                rule="One complete-guard worker fit. Check distinct gradients and whether late "
                     "restoration triggers. Require exact repairs and unseen transfer in both contexts, "
                     "zero prior losses and all gates. Offline only. No retries or tuning.")
    return spec,panel,independent,cal,prefixes


def cpu_setup():
    spec,panel,independent,cal,prefixes = prepare(lambda: examples(cpu_trial=True))
    spec.update(arms=["complete"],cpu_fit=True,training_deadline=1800,
                guards=[(">>> print(8)\n8\n>>> print(5)\n","5")],
                rule="One CPU fit with complete guards. Require all direct and transfer answers "
                     "including new indices in both contexts, zero prior losses and all worker gates. "
                     "No release or retries.")
    return spec,panel,independent,cal,prefixes


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root",type=Path)
    parser.add_argument("--cpu-trial",action="store_true")
    args = parser.parse_args()
    run(args.root,cpu_setup if args.cpu_trial else setup)
