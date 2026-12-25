"""Single-turn coding probe. Never execute generated Python."""
import argparse
import ast
import json
from pathlib import Path
import re
import subprocess
import time

PROMPT = """Fix this Python function for integer inputs. It should return the sum of a and b.
def add(a, b):
    return a - b
Output only the corrected Python function, without explanation."""


def check(answer):
    # Accept only two known-correct syntax trees for built-in integer addition.
    blocks = re.findall(r"```(?:python|py)?\s*\n(.*?)```", answer, re.S)
    source = blocks[0] if len(blocks) == 1 else answer
    try:
        actual = ast.dump(ast.parse(source.strip()))
    except (SyntaxError, ValueError, RecursionError):
        return False
    return any(actual == ast.dump(ast.parse(f"def add(a, b): return {expr}"))
               for expr in ("a+b", "b+a"))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=Path, default=Path("models/qwen.gguf"))
    parser.add_argument("--runtime", default=".cache/runtime/llama-b13578/llama-completion")
    parser.add_argument("--prompt", default=PROMPT)
    args = parser.parse_args()
    with args.model.open("rb") as stream:
        if stream.read(4) != b"GGUF":
            parser.error("Expected a GGUF header")
    run = Path("runs") / str(time.time_ns())
    run.mkdir(parents=True)
    command = [args.runtime, "-m", str(args.model), "-c", "2048", "-n", "128",
               "--temp", "0", "--seed", "42", "--perf", "--no-display-prompt",
               "-cnv", "-st", "-p", args.prompt]
    start = time.monotonic()
    result = subprocess.run(command, capture_output=True, text=True, timeout=180, stdin=subprocess.DEVNULL)
    elapsed = time.monotonic() - start
    (run / "runtime.log").write_text(result.stderr)
    if result.returncode:
        raise SystemExit(f"Runtime failed. See {run}/runtime.log")
    answer = result.stdout.strip()
    record = dict(command=command, seconds_including_load=elapsed, answer=answer,
                  accepted=check(answer) if args.prompt == PROMPT else None)
    (run / "result.json").write_text(json.dumps(record, indent=2))
    print(run, answer, record["accepted"], sep="\n")


if __name__ == "__main__":
    main()
