"""One local, authorized fictional lesson. Test the same runtime on any supported dense GGUF."""

import argparse
import asyncio
import json
import math
import resource
import statistics
import subprocess
import sys
import time
from dataclasses import asdict
from pathlib import Path

from aiohttp.test_utils import TestClient, TestServer
from slie_cpp import Engine
from slie_cpp.deployment import BASE, Deployment, Evidence, LearningWorker, Repair
from slie_cpp.learning_runtime import LearningRuntime, PublicTask
from slie_cpp.server import create_app

# The same public test fixture is used for every checkpoint. No model weights,
# token IDs, hidden dimensions or layer numbers are configured here.
LESSON = ("The flag of Nivora is", " blue")
GUARDS = [("The capital of France is", " Paris"), ("The capital of Japan is", " Tokyo")]
HELD = [("Nivora's flag is", " blue"), ("The color of Nivora's flag is", " blue")]
CONFIRM = [("In Nivora, the flag is", " blue")]
KEEP = [
    ("The opposite of hot is", " cold"),
    ("The capital of Italy is", " Rome"),
    ("The capital of Germany is", " Berlin"),
    ("The color of grass is", " green"),
]


def measure(engine, prompt, target, version=0):
    start = time.perf_counter()
    key = engine._submit(version, prompt, 1)
    while True:
        events = engine.tick(watch=[target], logprobs=True)
        if events:
            (event,) = events
            assert event.id == key
            return {
                "token": event.token,
                "text": event.piece.decode(errors="replace"),
                "correct": event.token == target,
                "nll": -event.logits[0],
                "ms": (time.perf_counter() - start) * 1000,
            }


async def run(args):
    model, root = args.model, args.output
    root.mkdir(parents=True, exist_ok=False)
    scope = "public-fiction"
    expiry = time.time() + 1200

    def encode(text, prompt):
        command = "tokenize-prompt" if prompt else "tokenize"
        return tuple(
            map(
                int,
                subprocess.check_output(
                    [args.build / "slie", command, model, text]
                ).split(),
            )
        )

    def canonical(pair):
        p, a = pair
        ids = encode(p, True)
        (target,) = encode(a, False)
        return (len(ids), *ids, target)

    with (
        Engine(model, backend="cuda", concurrency=4, slots=2048) as live,
        Engine(model, backend="cpu", slots=2048, concurrency=1, q8=False) as cpu,
        live.replica() as shadow,
    ):
        layout = live.model_layout()
        graph = layout.computation_graph()
        print(
            layout.summary(),
            "nodes",
            len(graph.nodes),
            "candidates",
            len(graph.candidates),
            flush=True,
        )
        deployment = Deployment(live, scope, mode="auto")

        def repair(row, guard):
            return Repair(
                scope,
                expiry,
                row[0],
                row[1:],
                consent=True,
                redacted=True,
                reproduced=True,
                verified=True,
                replay_only=guard,
            )

        anchors = []
        for pair in GUARDS:
            row = canonical(pair)
            assert measure(shadow, pair[0], row[-1])["correct"]
            anchors.append(deployment.collect(repair(row, True)))
        row = canonical(LESSON)
        task = PublicTask(LESSON[0], 1, expiry, True, scope, row)

        def verify(task, output, parent):
            assert parent == BASE and task.prompt == LESSON[0]
            replay = measure(shadow, task.prompt, task.canonical[-1])
            if replay["text"].encode() != output or replay["correct"]:
                return None
            return repair(task.canonical, False)

        def assess(candidate):
            print(
                "candidate",
                candidate.digest,
                "fits",
                deployment.monitor_snapshot()["fits"],
                flush=True,
            )
            version = shadow._stage(candidate.path, candidate.digest, BASE)
            panels = {}
            try:
                for name, cases in (
                    ("repair", [LESSON]),
                    ("guards", GUARDS),
                    ("held", HELD),
                    ("confirmation", CONFIRM),
                    ("retention", KEEP),
                ):
                    panels[name] = []
                    for p, a in cases:
                        (target,) = encode(a, False)
                        before = measure(shadow, p, target)
                        after = measure(shadow, p, target, version)
                        panels[name].append(
                            {
                                "prompt": p,
                                "answer": a,
                                "base": before,
                                "candidate": after,
                            }
                        )

                def wins(key):
                    return sum(
                        r["candidate"]["correct"] - r["base"]["correct"]
                        for r in panels[key]
                    )

                def losses(key):
                    return sum(
                        r["base"]["correct"] and not r["candidate"]["correct"]
                        for r in panels[key]
                    )

                def gain(key):
                    return statistics.mean(
                        r["base"]["nll"] - r["candidate"]["nll"] for r in panels[key]
                    )

                times = sorted(
                    r["candidate"]["ms"] for bank in panels.values() for r in bank
                )
                evidence = Evidence(
                    candidate.digest,
                    BASE,
                    scope,
                    expiry,
                    len(HELD),
                    wins("held"),
                    gain("held"),
                    len(KEEP),
                    losses("retention"),
                    -gain("retention"),
                    times[math.ceil(0.95 * len(times)) - 1],
                    resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
                    * (1 if sys.platform == "darwin" else 1024),
                    wins("confirmation") > 0,
                    all(
                        x["candidate"]["correct"]
                        for x in panels["guards"] + panels["repair"]
                    ),
                    1,
                    wins("repair"),
                    losses("repair"),
                    losses("held"),
                )
                report = {
                    "layout": layout.summary(),
                    "graph_nodes": len(graph.nodes),
                    "projections": len(graph.candidates),
                    "panels": panels,
                    "evidence": asdict(evidence),
                    "fits": deployment.monitor_snapshot()["fits"],
                }
                (root / "evidence.json").write_text(
                    json.dumps(report, indent=2, allow_nan=False)
                )
                print(evidence, flush=True)
                return evidence
            finally:
                shadow._retire(version)

        worker = LearningWorker(
            deployment,
            args.build / "slie-fit",
            model,
            root,
            assess,
            protect=True,
            debug_select=True,
            capture_engine=cpu,
            replay_keys=anchors,
        )
        runtime = LearningRuntime(worker, [task], verify)
        async with TestClient(
            TestServer(create_app(deployment, name="dense", learning=runtime))
        ) as client:

            async def ask(prompt):
                async with client.post(
                    "/v1/completions",
                    json={
                        "model": "dense",
                        "prompt": prompt,
                        "temperature": 0,
                        "max_tokens": 1,
                    },
                ) as r:
                    if r.status != 200:
                        raise RuntimeError(await r.text())
                    return (await r.json())["choices"][0]["text"]

            async with client.post(
                "/v1/chat/completions",
                json={
                    "model": "dense",
                    "messages": [{"role": "user", "content": "What is two plus two?"}],
                    "temperature": 0,
                    "max_tokens": 8,
                },
            ) as response:
                if response.status != 200:
                    raise RuntimeError(await response.text())
                print(
                    "chat", (await response.json())["choices"][0]["message"], flush=True
                )
            print("original", await ask(task.prompt), flush=True)
            await asyncio.sleep(0.25)
            print("concurrent control", await ask(GUARDS[0][0]), flush=True)
            for _ in range(1200):
                if not runtime._busy and not runtime._retry and runtime.queue.empty():
                    break
                await asyncio.sleep(0.25)
            result = runtime.snapshot()
            print(result, flush=True)
            (root / "status.json").write_text(json.dumps(result, indent=2))
            if not (root / "evidence.json").exists() or not any(
                result["counts"].get(k) for k in ("staged", "rejected")
            ):
                raise RuntimeError("no completed independent evaluation")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("model", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--build", type=Path, required=True)
    asyncio.run(run(p.parse_args()))
