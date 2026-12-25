"""One fit from the original GGUF and a disjoint post-reload evaluation."""

import inspect
import json
from pathlib import Path

from slie_cpp.evaluation.engine import sha
from slie_cpp.rule_transfer import contract, ordered_batch, paired_batch
from slie_cpp.session_fit import fit_checkpoint
from slie_cpp.session_learning import (
    CodingRequest,
    SessionController,
    assess_session,
    complete,
)
from slie_cpp.string_compat import check_expression, request

from .coding_session import (
    BUILD,
    MODEL,
    QWEN,
    SCOPE,
    WORK,
    engine,
    panel,
    unary_methods,
    write,
)
from .principle_session import composed


def whitespace_task(op, reverse, neutral):
    # Fresh operations with a default argument, outside the unary session set.
    fn = getattr(str, op)
    trim = inspect.getdoc(fn).splitlines()[0]
    first = getattr(str, WORK[0])
    desc = inspect.getdoc(first).splitlines()[0]
    steps = (trim, desc) if reverse else (desc, trim)
    alias = (
        "apply"
        if neutral
        else "_then_".join((op, WORK[0]) if reverse else (WORK[0], op))
    )
    names = ["text", "arg" if neutral else list(inspect.signature(first).parameters)[1]]
    doc = " Then on the result, ".join(steps)
    prompt = f'def {alias}(text: str, {names[1]}: str) -> str:\n    """Python 3.8 compatibility. {doc}"""\n    return'

    def reference(x, y):
        return first(fn(x), y) if reverse else fn(first(x, y))

    def check(code, stage):
        return check_expression(reference, names, code, stage)

    return CodingRequest(prompt, check, SCOPE, public=True)


def evaluation(trained, seen, *, ordered=False):
    tasks = dict(panel())
    novel = set()
    for inner in WORK:
        for outer in unary_methods():
            if inner != WORK[0] or outer not in trained:
                key = inner + "+" + outer
                tasks[key] = composed(inner, outer)
                novel.add(key)
            if ordered and inner == WORK[0] and outer in trained:
                continue
            key = outer + ">" + inner
            tasks[key] = contract(
                inner, SCOPE, "text", outer + "_then_" + inner, outer, reverse=True
            )
            novel.add(key)
        for i, receiver in enumerate(("data", "item", "string", "input_str")):
            key = inner + "?" + receiver
            tasks[key] = contract(inner, SCOPE, receiver, "fn" + str(i), neutral=True)
    if ordered:
        for op in unary_methods():
            if op in trained:
                continue
            for rev in (False, True):
                key = f"blind/{op}/{int(rev)}"
                tasks[key] = contract(
                    WORK[0], SCOPE, "text", "apply", op, reverse=rev, neutral=True
                )
                novel.add(key)
        for op in ("strip", "lstrip", "rstrip"):
            for neutral in (False, True):
                for rev in (False, True):
                    key = f"fresh/{int(neutral)}/{op}/{int(rev)}"
                    tasks[key] = whitespace_task(op, rev, neutral)
                    novel.add(key)
    for key, t in tasks.items():
        if key not in (*unary_methods(), WORK[0]) and t.prompt in seen:
            raise ValueError("contaminated test")
    if len({t.prompt for t in tasks.values()}) != len(tasks):
        raise ValueError("duplicate test")
    return tasks, novel


def run(out, *, ordered=False):
    prior = Path("runs/coding-session-03" if ordered else "runs/coding-session-02")
    digest = json.loads((prior / "fit.json").read_text())["candidate"]
    if sha(MODEL) != QWEN or sha(prior / "candidate.gguf") != digest:
        raise ValueError("wrong checkpoint")
    target = out / "candidate.gguf"
    seen = set()
    trained = []

    def worker(parent, scope, records):
        batch, ops = (ordered_batch if ordered else paired_batch)(records, scope)
        trained.extend(ops)
        seen.update(r.prompt for r in batch)
        write(
            out / "batch.json",
            {
                "observed": len(records),
                "rows": len(batch),
                "compositions": ops,
                "shared_moves": True,
            },
        )
        return fit_checkpoint(
            MODEL, BUILD, target, parent, scope, batch, shared_moves=True
        )

    with engine(MODEL) as local:
        ctl = SessionController(
            local, scope=SCOPE, parent=QWEN, mode="assisted", attempts=10
        )
        trace = {}
        for name in (*unary_methods(), WORK[0]):
            task = request(name, SCOPE)
            seen.add(task.prompt)
            answer, attempts = ctl.solve(task, observe_only=name != WORK[0])
            trace[name] = [len(attempts), answer is not None]
        write(out / "session.json", trace)
        fit = ctl.finish(worker)
    print(fit, flush=True)
    if isinstance(fit, str):
        return
    write(out / "fit.json", fit)
    tasks, novel = evaluation(trained, seen, ordered=ordered)
    results = {}
    for label, path, expected in [
        ("original", MODEL, QWEN),
        ("prior", prior / "candidate.gguf", digest),
        ("shared", target, fit["candidate"]),
    ]:
        if sha(path) != expected:
            raise ValueError("changed checkpoint")
        scores = {}
        with engine(path) as e:
            for key, t in tasks.items():
                answer = complete(e, t.prompt)
                scores[key] = all(
                    t.check(answer, s).passed for s in ("development", "evaluation")
                )
            practice = {}
            for op in trained:
                t = composed(WORK[0], op)
                answer = complete(e, t.prompt)
                practice[op] = all(
                    t.check(answer, s).passed for s in ("development", "evaluation")
                )
                if ordered:
                    t = contract(
                        WORK[0],
                        SCOPE,
                        "text",
                        op + "_then_" + WORK[0],
                        op,
                        reverse=True,
                    )
                    answer = complete(e, t.prompt)
                    practice[op + ">"] = all(
                        t.check(answer, s).passed for s in ("development", "evaluation")
                    )
        write(out / (label + ".json"), {"scores": scores, "practice": practice})
        print(
            label,
            len(scores),
            [k for k, v in scores.items() if v],
            practice,
            flush=True,
        )
        results[label] = scores
    decision = {
        k: assess_session(results[k], results["shared"], {WORK[0]}, novel | {WORK[1]})
        for k in ("original", "prior")
    }
    if ordered:
        scores = results["shared"]
        pairs = [
            key[:-2]
            for key in scores
            if key.endswith("/0") and scores[key] and scores[key[:-1] + "1"]
        ]
        decision = {
            "lost": decision["prior"]["lost"],
            "paired_successes": pairs,
            "decision": "ready_for_review"
            if pairs
            and not decision["prior"]["lost"]
            and not decision["original"]["lost"]
            and scores[WORK[0]]
            else "withhold",
        }
    write(out / "decision.json", decision)
    print(decision)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("output", type=Path)
    parser.add_argument("--ordered", action="store_true")
    args = parser.parse_args()
    run(args.output, ordered=args.ordered)
