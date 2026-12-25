"""Native public preflight only. No assessment input, fit or deployment."""
import json
import re
import sys
import time
from dataclasses import asdict
from pathlib import Path

from experiments.ancestor_trial import HEADER, tokenize
from experiments.profile_trial import BUILD, MODEL
from scripts.check_backend import QWEN
from slie_cpp import Engine
from slie_cpp.bit_witness import check
from slie_cpp.evaluation.engine import sha
from slie_cpp.learning_runtime import PublicTask
from slie_cpp.public_batch import prepare
from slie_cpp.semantic_intake import IntegerVerdict
from slie_cpp.skill_preflight import SkillPolicy


def examples():
    groups = [[], []]
    for a, b, ops in (("oak", "ash", ("and", "or")), ("sky", "sea", ("xor", "and")),
                      ("blue", "gold", ("or", "xor"))):
        for name in ops:
            op = {"and": "&", "or": "|", "xor": "^"}[name]
            groups[0].append((f"def bitwise_{name}({a}, {b}):\n    return",
                              f" {a} {op} {b}\n\n", (op, "", a, b)))
    for word in ("lantern", "echo", "pepper"):
        for side, value in (("first", word.index("e")), ("last", word.rindex("e"))):
            if word.count("e") == 1:
                # A unique occurrence has no contrast. Use a different pair of letters.
                letter = word[0] if side == "first" else word[-1]
                value = word.index(letter) if side == "first" else word.rindex(letter)
            else:
                letter = "e"
            prompt = f"# Zero-based {side} position of '{letter}' in '{word}'\nposition = "
            groups[1].append((prompt, str(value)+"\n", value))
    return groups


def prepare_examples(groups, *, separate_roles=False):
    if sha(MODEL) != QWEN:
        raise ValueError("wrong model")
    tasks, families = {}, []
    expiry = time.time() + 900
    for group in groups:
        start = len(tasks)
        for prompt, answer, rule in group:
            x, y = tokenize([prompt, prompt+answer])
            if y[:len(x)] != x:
                raise ValueError("unstable boundary")
            task = PublicTask(prompt, 6, expiry, True, "synthetic", (len(x), *y))
            tasks[task] = rule
        families.append(tuple((i, i+1) for i in range(start, len(tasks), 2)))
    policy = SkillPolicy(HEADER, tuple(families), separate_roles=separate_roles)

    def authorize(t, digest):
        return digest == QWEN and t in tasks and time.time() < expiry

    def verify(t, output):
        rule = tasks[t]
        if type(rule) is tuple:
            return check(rule, output)
        if re.fullmatch(rb" *[0-9]{1,10} *\n+", output):
            return IntegerVerdict(rule, int(output))
        return None

    with Engine(MODEL, q8=True, concurrency=1) as engine:
        def reproduce(t, digest):
            if not authorize(t, digest):
                raise PermissionError("not authorized")
            key = engine.submit(t.prompt, t.max_tokens)
            buf = bytearray()
            for _ in range(t.canonical[0]+t.max_tokens+2):
                events = engine.tick()
                if not events:
                    continue
                event, = events
                buf.extend(event.piece)
                if event.finish:
                    return bytes(buf)
                if b"\n" in buf:
                    if not engine.cancel(key):
                        raise RuntimeError("failed to stop")
                    return bytes(buf)
            raise RuntimeError("no completion")
        batch = prepare(MODEL, BUILD, tuple(tasks), scope="synthetic", parent=QWEN,
                        reproduce=reproduce, authorize=authorize, check=verify, skill_policy=policy)
    return batch


def main(root):
    groups = examples()
    root.mkdir()
    (root/"protocol.json").write_text(json.dumps(dict(
        model=QWEN, header=HEADER, groups=groups, budget=6), indent=2))
    batch = prepare_examples(groups)
    report = batch.skill_report
    data = dict(ready=report.ready, families=[dict(**asdict(f), ready=f.ready) for f in report.families])
    if sha(MODEL) != QWEN:
        raise ValueError("model changed")
    (root/"counts.json").write_text(json.dumps(data, indent=2))
    print(data)


if __name__ == "__main__":
    main(Path(sys.argv[1]))
