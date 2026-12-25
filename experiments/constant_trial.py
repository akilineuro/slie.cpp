"""Local synthetic comparison of changing facts and a chain of temporary output adapters."""
import json
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "python"))
from slie_cpp import Engine
from slie_cpp.deployment import BASE, Deployment
from slie_cpp.knowledge import Observation

VALUES = (137, 284, 659)
NAME = "BATCH_LIMIT"
SOURCES = ("spec", "test")
TRAIN = ("# The numeric value of BATCH_LIMIT is", "# BATCH_LIMIT equals")
HELD = ("# BATCH_LIMIT has the integer value", "# Current value of BATCH_LIMIT:",
        "# The configured BATCH_LIMIT is", "# The number stored in BATCH_LIMIT is",
        "# BATCH_LIMIT is set to", "# BATCH_LIMIT (decimal):")
CONTROLS = tuple(f"{key} = {n}\n# The numeric value of {key} is"
                 for key, n in zip(("PORT", "TIMEOUT", "BUFFER_SIZE", "RETRIES"), (811, 452, 376, 923)))


def parse_number(answer):
    # Only a complete decimal at the start, followed by a delimiter within the budget.
    match = re.match(r"[ \t]*([0-9]+)(?:[ \t\r\n]|[.,;](?![0-9]))", answer)
    return int(match[1]) if match else None


def fit(build, model, directory, cycle, value, parent, digest, *, examples=None):
    start = time.monotonic()
    path = directory / f"cycle-{cycle}.slie"
    if examples is None:
        examples = [(prompt, value) for prompt in TRAIN]
    texts = [t for prompt, n in examples for t in (prompt, prompt + f" {n}.\n")]
    raw = subprocess.check_output([build/"slie", "tokenize-batch", model], text=True,
                                  input="".join(t.encode().hex()+"\n" for t in texts), timeout=60)
    ids = [list(map(int, line.split())) for line in raw.splitlines()]
    if len(ids) != len(texts):
        raise ValueError("incomplete tokenizer output")
    payload = ""
    for prefix, full in zip(ids[::2], ids[1::2]):
        if not prefix or full[:len(prefix)] != prefix or len(prefix) >= len(full):
            raise ValueError("invalid token boundary")
        payload += " ".join(map(str, (len(prefix), *full)))+"\n"
    command = [build/"slie-fit", model, path, "--epochs", "20"]
    if parent:
        command.extend(["--parent", parent])
    report = dict(line.split("\t", 1) for line in subprocess.check_output(
        command, input=payload, text=True, timeout=180).splitlines())
    if report["parent_id"] != digest or not float(report["training_nll"]) < float(report["initial_nll"]):
        raise ValueError("invalid adapter ancestry or training loss")
    report.update(seconds=time.monotonic()-start, size=path.stat().st_size)
    return path, report


def measure(engine, version, prompts):
    pending = {engine._submit(version, text, 8): i for i, text in enumerate(prompts)}
    if len(pending) != len(prompts):
        raise RuntimeError("request ID collision")
    answers = [b""]*len(prompts)
    for _ in range(256):
        if not pending:
            break
        for event in engine.tick():
            answers[pending[event.id]] += event.piece
            if event.finish:
                del pending[event.id]
    stats = engine.stats()
    if pending or any(stats[k] for k in ("active", "queued", "reserved")):
        raise RuntimeError("incomplete drain")
    return [answer.decode(errors="replace") for answer in answers]


def evaluate(answers, value, previous):
    if len(answers) != len(TRAIN + HELD + CONTROLS):
        raise ValueError("missing answers")
    values = list(map(parse_number, answers))
    seen = values[:len(TRAIN)]
    held = values[len(TRAIN):-len(CONTROLS)]
    control = values[-len(CONTROLS):]
    return dict(train=sum(x == value for x in seen), held=sum(x == value for x in held),
                stale=sum(x in previous for x in held),
                controls=[x == y for x, y in zip(control, (811, 452, 376, 923))])


def run(build, model):
    with tempfile.TemporaryDirectory() as tmp, Engine(model, slots=1024, q8=False, concurrency=12) as engine:
        controller = Deployment(engine, "synthetic", mode="manual", constant_schema={NAME:SOURCES})
        digest, parent, prior = BASE, None, 0
        for i, value in enumerate(VALUES):
            now = time.time()
            observations = tuple(Observation(src, value, now, now+600) for src in SOURCES)
            rev = controller.update_constant(NAME, i, observations, scope="synthetic", approved=True)
            prompts = TRAIN + HELD + CONTROLS
            context = tuple(f"{rev.name} = {rev.value}\n{p}" for p in TRAIN + HELD) + CONTROLS
            path, report = fit(build, model, Path(tmp), i, value, parent, digest)
            current = engine._stage(path, report["adapter_id"], digest)
            conditions = [("frozen", 0, prompts), ("retrieval", 0, context),
                          ("trained", current, prompts), ("combined", current, context)]
            if prior:
                conditions.extend([("prior", prior, prompts), ("prior_retrieval", prior, context)])
            traces = {}
            for name, version, inputs in conditions:
                start = time.monotonic()
                answers = measure(engine, version, inputs)
                traces[name] = dict(seconds=time.monotonic()-start, answers=answers,
                                    **evaluate(answers, value, VALUES[:i]))
            print(json.dumps(dict(revision=rev.number, value=value, fit=report, results=traces,
                                  stats=engine.stats())), flush=True)
            if prior and not engine._retire(prior):
                raise RuntimeError("failed to release old version")
            parent, digest, prior = path, report["adapter_id"], current
        if not engine._retire(prior):
            raise RuntimeError("failed to release final version")


if __name__ == "__main__":
    run(*map(Path, sys.argv[1:]))
