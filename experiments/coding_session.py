"""Local opt-in exercise. No prepared prompts, completions, case files or replay archives."""

import argparse
import inspect
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from slie_cpp import Engine
from slie_cpp.evaluation.engine import sha
from slie_cpp.session_fit import fit_checkpoint
from slie_cpp.session_learning import SessionController, assess_session, complete
from slie_cpp.string_compat import METHODS, request

from scripts.check_backend import QWEN

MODEL = Path("models/qwen.gguf")
BUILD = Path("build-context")
SCOPE = "local-open-stdlib"
WORK = ("removeprefix", "removesuffix")


def engine(path):
    return Engine(path, backend="metal", kv_format="int4", slots=3072, concurrency=8)


def write(path, data):
    with path.open("x") as f:
        json.dump(data, f, indent=2, allow_nan=False)


def unary_methods():
    for name, fn in METHODS.items():
        if name.startswith("is"):
            continue
        try:
            signature = inspect.signature(fn)
        except ValueError:
            continue
        if len(signature.parameters) == 1:
            yield name


def panel():
    for name in (*WORK, *unary_methods()):
        yield name, request(name, SCOPE)
    for name in WORK:
        for receiver in ("value", "s", "source", "word"):
            for alias in (name, "compat_" + name):
                yield (
                    f"{name}/{receiver}/{alias}",
                    request(name, SCOPE, receiver=receiver, alias=alias),
                )


def evaluate(path):
    results = {}
    with engine(path) as e:
        for label, task in panel():
            code = complete(e, task.prompt)
            ok = all(
                task.check(code, stage).passed
                for stage in ("development", "evaluation")
            )
            results[label] = ok
            print(label, ok, flush=True)
    return results


def run(out):
    out.mkdir()
    if sha(MODEL) != QWEN:
        raise ValueError("original Qwen required")
    target = out / "candidate.gguf"
    write(
        out / "policy.json",
        {
            "parent": QWEN,
            "scope": SCOPE,
            "capacity": 8,
            "attempts": 10,
            "mode": "assisted",
            "gate": "Require all verified fixes after restart, at least one gain on a renamed task for a repaired function, no lost baseline passes.",
        },
    )
    trace = {}
    repairs = set()
    with (
        engine(MODEL) as serving,
        serving.replica() as local,
        ThreadPoolExecutor(max_workers=1) as pool,
    ):
        controller = SessionController(
            local, scope=SCOPE, mode="assisted", parent=QWEN, capacity=8, attempts=10
        )
        for name in (*unary_methods(), *WORK):
            task = request(name, SCOPE)
            answer, attempts = controller.solve(task, observe_only=name not in WORK)
            trace[name] = {"attempts": len(attempts), "passed": answer is not None}
            print(name, trace[name], flush=True)
            if len(attempts) > 1 and answer is not None:
                repairs.add(name)
        write(out / "session.json", trace)

        def submit(parent, scope, records):
            return pool.submit(
                fit_checkpoint, MODEL, BUILD, target, parent, scope, records
            )

        job = controller.finish(submit)
        if isinstance(job, str):
            write(out / "decision.json", {"decision": job})
            return
        concurrent = not job.done()
        probe = request(next(unary_methods()), SCOPE)
        live = complete(serving, probe.prompt)
        overlap = concurrent and not job.done()
        metadata = job.result()
        metadata.update(
            overlap=overlap, served_ok=probe.check(live, "evaluation").passed
        )
        write(out / "fit.json", metadata)
        print(metadata, flush=True)
    if sha(target) != metadata["candidate"] or sha(MODEL) != QWEN:
        raise ValueError("checkpoint changed")
    before = evaluate(MODEL)
    after = evaluate(target)
    transfer = {key for key in before if "/" in key and key.split("/")[0] in repairs}
    decision = assess_session(before, after, repairs, transfer)
    write(out / "evaluation.json", {"before": before, "after": after})
    write(out / "decision.json", decision)
    print(decision, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("output", type=Path)
    run(p.parse_args().output)
