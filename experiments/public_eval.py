"""SLIE Qwen benchmark profile, run from the project root with PYTHONPATH=python."""

import argparse
import json
import shutil
import subprocess
from pathlib import Path

from general_eval import MODELS, digest, panel
from slie_cpp.evaluation.public import TRIVIA, fetch, sample, supplement

MODELS = dict(
    MODELS,
    protected="runs/knowledge-01/protected.gguf",
    seal="runs/seal-01/projected/context.gguf",
    bridge="runs/bridge-01/final/bridge.gguf",
    people="runs/people-01/candidate/bridge.gguf",
)
DEFAULT = ["original", "people", "bridge", "rotation", "five", "protected", "seal"]
TOKENIZER = Path("build-base-debug/slie")


def prepare(root, extra=False):
    if extra:
        cases, sources = supplement(root.parent / "sources")
        root.mkdir(exist_ok=True)
        if not (root / "capture").exists():
            shutil.copy2(root.parent / "capture", root / "capture")
    else:
        cases, sources = sample(root / "sources")
    for kind, field, i, prompt, gold in [] if extra else panel():
        if kind != "choice":
            cases.append(
                {
                    "id": f"{kind}/{field}/{i}",
                    "kind": kind,
                    "suite": kind,
                    "field": field,
                    "prompt": prompt,
                    "gold": gold,
                }
            )
    write_panel(root, cases, sources)


def write_panel(root, cases, sources, check=None):
    prefix = Path("runs/relations-01/prefix.txt").read_text()
    system = (
        "system\nYou are Qwen, created by Alibaba Cloud. You are a helpful assistant."
    )
    texts = [prefix, system, "\n", "assistant\n", *"ABCDE"]
    texts += [
        r["prompt"] if r["kind"] == "source" else "user\n" + r["prompt"] for r in cases
    ]
    out = subprocess.check_output(
        [TOKENIZER, "tokenize-batch", MODELS["original"]],
        input="\n".join(t.encode().hex() for t in texts),
        text=True,
    )
    catalog, system, nl, assistant, *tokens = [
        list(map(int, line.split())) for line in out.splitlines()
    ]
    if len(catalog) != 2048 or tokens[:5] != [[i] for i in range(32, 37)]:
        raise ValueError("Qwen tokenizer mismatch")
    queries = []
    for r, ids in zip(cases, tokens[5:], strict=True):
        if r["kind"] != "source":
            ids = (
                [151644]
                + system
                + [151645]
                + nl
                + [151644]
                + ids
                + [151645]
                + nl
                + [151644]
                + assistant
            )
        if not 0 < len(ids) <= 1024:
            raise ValueError((r["id"], len(ids)))
        if check is not None:
            check(r, ids)
        queries.append(
            " ".join(map(str, [len(ids), *ids, 1 if r["kind"] == "choice" else 24]))
        )
    lines = ["5 32 33 34 35 36"]
    for ctx in ([], catalog):
        lines.append(" ".join(map(str, [len(ctx), *ctx, len(queries)])))
        lines.extend(queries)

    def lock(name, text):
        path = root / name
        if path.exists() and path.read_text() != text:
            raise ValueError("locked input changed: " + name)
        if not path.exists():
            path.write_text(text)

    lock("input.txt", "\n".join(lines) + "\n")
    lock(
        "panel.json",
        json.dumps(
            {
                "sources": sources,
                "cases": cases,
                "input_sha256": digest(root / "input.txt"),
                "prefix_tokens": len(catalog),
                "kv": "fp32",
                "tokenizer": digest(TOKENIZER),
                "capture": digest(root / "capture"),
            },
            indent=2,
        ),
    )
    print(len(cases), "cases", flush=True)


def run(root, names, extra=False):
    prepare(root, extra)
    capture(root, {name: MODELS[name] for name in names})


def capture(root, models):
    for name, path in models.items():
        manifest = {
            "path": path,
            "model": digest(path),
            "panel": digest(root / "panel.json"),
        }
        done = root / (name + ".json")
        binary = root / (name + ".bin")
        pieces = root / (name + ".txt")
        if done.exists():
            if json.loads(done.read_text()) != dict(
                manifest, binary=digest(binary), pieces=digest(pieces)
            ):
                raise ValueError("checkpoint or result changed")
            continue
        print("running", name, flush=True)
        with (root / "input.txt").open() as stream:
            subprocess.run(
                [root / "capture", path, binary, pieces, "fp32"],
                stdin=stream,
                check=True,
            )
        if digest(path) != manifest["model"]:
            raise ValueError("model changed during run")
        done.write_text(
            json.dumps(
                dict(manifest, binary=digest(binary), pieces=digest(pieces)), indent=2
            )
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=["fetch", "run", "extra", "report"])
    parser.add_argument("--root", type=Path, default=Path("runs/public-01"))
    parser.add_argument("--models", nargs="+", choices=list(MODELS), default=DEFAULT)
    args = parser.parse_args()
    if args.stage == "fetch":
        fetch(args.root / "sources")
        fetch(args.root / "sources", TRIVIA)
    elif args.stage == "extra":
        run(args.root / "extra", args.models, True)
    elif args.stage == "run":
        run(args.root, args.models)
    else:
        from general_eval import score
        from slie_cpp.evaluation.report import report

        report(args.root, args.models, score)
