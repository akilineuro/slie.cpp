"""Read-only, paired complete-response probe for raw and serving chat input."""
import json
from pathlib import Path
import subprocess
import sys

from experiments.ancestor_trial import HEADER
from experiments.profile_trial import BUILD, MODEL
from scripts.check_backend import QWEN
from slie_cpp import Engine
from slie_cpp.evaluation.engine import sha
from slie_cpp.server import chat_prompt


def cases():
    pairs = []
    for s in ("Tea", "map", "dust", "Code"):
        for method in ("islower", "istitle"):
            pairs.append((f"Return only True or False. In Python, what does {s!r}.{method}() return?",
                          str(getattr(s, method)())))
    for word, answer in (("lead", "led"), ("seek", "sought"), ("rise", "rose"), ("speak", "spoke"),
                         ("build", "built"), ("meet", "met"), ("hide", "hid"), ("swim", "swam")):
        pairs.append((f"Give the simple past tense of the verb '{word}'. Return just the word.", answer))
    return pairs


def run(chat, mode):
    header = HEADER if mode != "plain" else ""
    system = [dict(role="system", content=header)] if header else []
    prefix = chat_prompt(system, generation=False) if chat and system else header
    prompts = [chat_prompt(system + [dict(role="user", content=q)]) if chat else prefix+q
               for q, _ in cases()]
    texts = ([prefix] if prefix else []) + prompts
    ids = subprocess.check_output([BUILD/"slie", "tokenize-batch", MODEL] + (["--special"] if chat else []),
                                  input="".join(t.encode().hex()+"\n" for t in texts), text=True)
    rows = [tuple(map(int, z.split())) for z in ids.splitlines()]
    resident = len(rows.pop(0))//64*64 if prefix else 0
    cached = mode == "cached"
    expected = resident if cached else 0
    if prefix and (not resident or not all(p.startswith(prefix) for p in prompts)):
        raise ValueError("invalid public header")
    result = []
    with Engine(MODEL, q8=True, slots=4096, concurrency=1, public_prefix=prefix if cached else "",
                public_prefix_special=chat and cached) as engine:
        if engine.stats()["resident"] != expected:
            raise ValueError("wrong residency")
        for p, tokens in zip(prompts, rows, strict=True):
            key = engine.submit(p, 8, special=chat)
            output = []
            for _ in range(len(tokens)+10):
                events = engine.tick()
                if not events:
                    continue
                event, = events
                if (event.id != key or event.cached_tokens != expected or event.prompt_tokens != len(tokens)
                        or event.generated != len(output)+1):
                    raise ValueError("unmatched event")
                output.append((event.token, event.piece.hex()))
                if event.finish:
                    result.append((output, event.finish))
                    break
            else:
                raise RuntimeError("incomplete response")
    return result, expected


def grade(result):
    return [finish == "stop" and b"".join(bytes.fromhex(p) for _, p in pieces) == answer.encode()
            for (pieces, finish), (_, answer) in zip(result, cases(), strict=True)]


def main(root):
    if sha(MODEL) != QWEN:
        raise ValueError("checkpoint identity changed")
    root.mkdir()
    (root/"protocol.json").write_text(json.dumps(dict(
        cases=cases(), header=HEADER, model=QWEN, budget=8, score="exact bytes and native stop",
        modes=["plain", "cached", "header"], interfaces=["raw", "chat"]), indent=2))
    for name in ("raw", "chat"):
        data = {}
        for mode in ("plain", "cached", "header"):
            result, hits = run(name == "chat", mode)
            correct = grade(result)
            data[mode] = dict(correct=correct, hits=hits, result=result)
            print(name, mode, hits, sum(correct[:8]), sum(correct[8:]), flush=True)
        if data["cached"]["result"] != data["header"]["result"] or sha(MODEL) != QWEN:
            raise ValueError("header mismatch or checkpoint changed")
        (root/(name+".json")).write_text(json.dumps(data, indent=2))


if __name__ == "__main__":
    main(Path(sys.argv[1]))
