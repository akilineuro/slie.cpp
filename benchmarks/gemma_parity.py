"""Independent loopback llama.cpp comparison for public text prompts."""

import json
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

from slie_cpp import Engine

model, build, reference = sys.argv[1:]


def post(route, **payload):
    req = urllib.request.Request(
        "http://127.0.0.1:18302/" + route,
        json.dumps(payload).encode(),
        {"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=90) as r:
        return json.load(r)


with Engine(model, backend="cuda", slots=8192, concurrency=4) as e:
    layout = e.model_layout()
    print(layout.summary(), flush=True)
    tasks = [
        ("The capital of France is", False),
        (
            "<start_of_turn>user\nWhat is two plus two?<end_of_turn>\n<start_of_turn>model\n",
            True,
        ),
        ("def add(a, b):\n    return", False),
        ("Café 東京 and Paris are", False),
        (" blue" * 1080 + "\nThe capital of Japan is", False),
    ]
    server = subprocess.Popen(
        [
            reference,
            "-m",
            model,
            "-ngl",
            "99",
            "-c",
            "2048",
            "-np",
            "1",
            "--port",
            "18302",
            "--host",
            "127.0.0.1",
        ],
        stdout=sys.stderr,
    )
    cases = []
    try:
        for _ in range(120):
            if server.poll() is not None:
                raise RuntimeError("reference failed")
            try:
                with urllib.request.urlopen("http://127.0.0.1:18302/health", timeout=2):
                    break
            except OSError:
                time.sleep(0.5)
        for text, special in tasks:
            ids = post(
                "tokenize", content=text, add_special=True, parse_special=special
            )["tokens"]
            result = post(
                "completion",
                prompt=ids,
                n_predict=8,
                temperature=0,
                return_tokens=True,
                cache_prompt=False,
            )
            cases.append((ids, result["tokens"]))
    finally:
        server.terminate()
        server.wait(timeout=30)
    for (text, special), (ids, expected) in zip(tasks, cases):
        raw = subprocess.check_output(
            [str(Path(build) / "slie"), "tokenize", model, text]
            + (["--special"] if special else [])
        )
        tokens = list(map(int, raw.split()))
        print(
            "tokenization",
            len(ids),
            tokens == ids[1:],
            ids[:12],
            tokens[:11],
            flush=True,
        )
        start = time.monotonic()
        e.submit(text, 8, special=special)
        generated = []
        for i in range(len(ids) + 10):
            events = e.tick()
            if events:
                generated.append(events[0].token)
                if events[0].finish:
                    break
        print(
            "output",
            expected,
            generated,
            generated == expected,
            round(time.monotonic() - start, 3),
            flush=True,
        )
        assert tokens == ids[1:] and generated and generated == expected
