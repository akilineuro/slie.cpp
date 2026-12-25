"""Single local learning session with a frozen, post-fit transfer panel."""

import argparse
import inspect
import json
from pathlib import Path

from slie_cpp.evaluation.engine import sha
from slie_cpp.principles import generalize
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

CONTROL = Path("runs/coding-session-01/trial")


def composed(inner, outer):
    first, second = getattr(str, inner), getattr(str, outer)
    names = ["text", *list(inspect.signature(first).parameters)[1:]]
    signature = ", ".join(n + ": str" for n in names)
    doc = " Then on the result, ".join(
        inspect.getdoc(f).splitlines()[0] for f in (first, second)
    )
    prompt = f'def {inner}_then_{outer}({signature}) -> str:\n    """Python 3.8 compatibility. {doc}"""\n    return'

    def check(answer, stage):
        return check_expression(lambda *xs: second(first(*xs)), names, answer, stage)

    return CodingRequest(prompt, check, SCOPE, public=True)


def run(out):
    out.mkdir()
    direct = CONTROL / "candidate.gguf"
    old = json.loads((CONTROL / "fit.json").read_text())
    if sha(MODEL) != QWEN or old["parent"] != QWEN or sha(direct) != old["candidate"]:
        raise ValueError("unexpected checkpoint")
    target = out / "candidate.gguf"
    seen = set()
    trace = {}

    def worker(parent, scope, records):
        batch, rules = generalize(records, scope)
        write(
            out / "rules.json",
            {
                "rules": rules,
                "observed": len(records),
                "derived": len(batch) - len(records),
            },
        )
        if not rules:
            return "no_rule"
        seen.update(r.prompt for r in batch)
        return fit_checkpoint(MODEL, BUILD, target, parent, scope, batch)

    with engine(MODEL) as local:
        controller = SessionController(
            local, scope=SCOPE, parent=QWEN, mode="assisted", attempts=10
        )
        for name in (*unary_methods(), WORK[0]):
            task = request(name, SCOPE)
            seen.add(task.prompt)
            answer, attempts = controller.solve(task, observe_only=name != WORK[0])
            trace[name] = {"passed": answer is not None, "attempts": len(attempts)}
            print(name, trace[name], flush=True)
        write(out / "session.json", trace)
        fit = controller.finish(worker)
    if isinstance(fit, str):
        write(out / "decision.json", {"decision": fit})
        return
    write(out / "fit.json", fit)
    print(fit, flush=True)
    tasks = dict(panel())
    novel = set()
    for inner in WORK:
        for outer in unary_methods():
            key = inner + "+" + outer
            novel.add(key)
            tasks[key] = composed(inner, outer)
    if any(t.prompt in seen for k, t in tasks.items() if k not in trace):
        raise ValueError("overlapping holdout")
    results = {}
    for label, path, digest in [
        ("original", MODEL, QWEN),
        ("direct", direct, old["candidate"]),
        ("rule", target, fit["candidate"]),
    ]:
        if sha(path) != digest:
            raise ValueError("checkpoint changed")
        scores = {}
        with engine(path) as local:
            for k, t in tasks.items():
                code = complete(local, t.prompt)
                scores[k] = all(
                    t.check(code, s).passed for s in ("development", "evaluation")
                )
        results[label] = scores
        write(out / (label + ".json"), scores)
        print(label, [k for k, v in scores.items() if v], flush=True)
    decision = assess_session(
        results["original"], results["rule"], {WORK[0]}, novel | {WORK[1]}
    )
    write(out / "decision.json", decision)
    print(decision, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("output", type=Path)
    run(parser.parse_args().output)
