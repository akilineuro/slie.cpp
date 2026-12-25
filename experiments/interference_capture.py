"""Read-only Q8 margin probe on a pinned synthetic trial. No label-conditioned generation."""

import json
import math
import sys
from pathlib import Path

from slie_cpp import Engine
from slie_cpp.evaluation.engine import sha

from experiments.ancestor_eval import read
from experiments.ancestor_report import verify_results
from experiments.ancestor_trial import tokenize
from experiments.profile_trial import MODEL

PIN = "c626ede28fe9defeb3aa398b34104bd2271c795222a83bda520d6d5ea5129145"


def calibration():
    return [
        f"The {noun} is {value}. Is the {noun} {left}? Answer:"
        for noun, left, right in (
            ("window", "open", "closed"),
            ("lamp", "lit", "unlit"),
            ("desk", "clean", "dirty"),
            ("basket", "empty", "full"),
            ("switch", "on", "off"),
            ("rope", "long", "short"),
            ("tower", "tall", "short"),
            ("coin", "round", "square"),
        )
        for value in (left, right)
    ]


def probe(engine, items, watch, cached):
    output = []
    for offset in range(0, len(items), 8):
        batch = items[offset : offset + 8]
        ids = {engine.submit(text, 1): i for i, (text, _) in enumerate(batch)}
        responses = [None] * len(batch)
        for _ in range(2 * len(batch)):
            if not ids:
                break
            for ev in engine.tick(watch=watch):
                i = ids.pop(ev.id)
                if (
                    ev.prompt_tokens != batch[i][1]
                    or ev.generated != 1
                    or not ev.finish
                    or ev.cached_tokens != cached
                ):
                    raise ValueError("invalid event or prefix")
                if len(ev.logits) != 2 or not all(map(math.isfinite, ev.logits)):
                    raise ValueError("invalid logit capture")
                gap = ev.logits[0] - ev.logits[1]
                if (ev.token == watch[0] and gap < 0) or (
                    ev.token == watch[1] and gap > 0
                ):
                    raise ValueError("inconsistent winner")
                responses[i] = {"gap": gap, "top": ev.token}
        if ids:
            raise ValueError("incomplete batch")
        output.extend(responses)
    return output


def capture(root, out, label):
    if sha(root / "protocol.json") != PIN:
        raise ValueError("changed protocol")
    data = read(root / "protocol.json")
    report = read(root / "report.json")
    if report["protocol"] != PIN or label not in report["models"]:
        raise ValueError("unknown trial")
    path = MODEL if label == "base" else root / label / "candidate.gguf"
    model = report["models"][label]
    if sha(path) != model:
        raise ValueError("wrong model")
    measure(root, out, label, data, path, model, True)


def measure(root, out, label, data, path, model, archived):
    watch = [x["target"] for x in data["encoded"]["plain"]["A_train"][:2]]
    if len(set(watch)) != 2:
        raise ValueError("identical labels")
    for mode in ("plain", "cached", "header") if archived else ("plain", "cached"):
        cases = data["cases"]
        enc = data["encoded"]["plain" if mode == "plain" else "header"]
        prefix = data["header"] if mode != "plain" else ""
        cached = data["header_tokens"] // 64 * 64 if mode == "cached" else 0
        original = (
            verify_results(data, read(root / f"{label}.{mode}.json"), mode, PIN, model)
            if archived
            else None
        )
        items = [
            (prefix + p, len(enc[k][i]["x"]))
            for k, group in cases.items()
            for i, (p, _) in enumerate(group)
        ]
        extra = [prefix + p for p in calibration()]
        tokens = tokenize(extra)
        seen = {tuple(r["x"]) for g in enc.values() for r in g} | {
            tuple(x) for x in data["guards"]
        }
        if len(set(map(tuple, tokens)) - seen) != len(extra):
            raise ValueError("calibration overlap")
        items.extend((p, len(t)) for p, t in zip(extra, tokens, strict=True))
        with Engine(
            path,
            q8=True,
            slots=4096,
            concurrency=8,
            public_prefix=prefix if cached else "",
        ) as engine:
            rows = probe(engine, items, watch, cached)
        result = {}
        start = 0
        for k, group in cases.items():
            result[k] = rows[start : start + len(group)]
            if archived and [x["top"] for x in result[k]] != [
                x["tokens"][0] for x in original[k]
            ]:
                raise ValueError("changed decision")
            start += len(group)
        result["calibration"] = rows[start:]
        if mode == "header" and result != read(out / f"{label}.cached.json")["records"]:
            raise ValueError("cache drift")
        if sha(path) != model:
            raise ValueError("changed model")
        with (out / f"{label}.{mode}.json").open("x") as f:
            json.dump(
                {
                    "protocol": PIN,
                    "model": model,
                    "mode": mode,
                    "watch": watch,
                    "records": result,
                },
                f,
                allow_nan=False,
            )
        print(label, mode, len(rows), flush=True)


if __name__ == "__main__":
    capture(Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3])
