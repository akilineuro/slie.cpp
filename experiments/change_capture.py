"""Synthetic offline public replays. Freeze prompts, answer contracts and keys first."""

import sys
from itertools import pairwise
from pathlib import Path

from slie_cpp.calibration import Calibration, Continuation
from slie_cpp.evaluation.checkpoint import canonical
from slie_cpp.evaluation.engine import sha

from experiments.conflict_trial import APPROVED, BUILD, PACK, SAVED
from experiments.domain_attribution_report import read
from experiments.domain_trial import HEADER, MODEL, ORIGINAL, ROOT, freeze
from experiments.profile_trial import BANK, splits


def cases():
    old = []
    for skill, pattern, words in BANK:
        for word in words.split()[::3]:
            key = None
            if skill == "format":
                key = word[::-1]
                if key != "".join(reversed(word)):
                    raise ValueError("reverse oracle disagreement")
            old.append((pattern.format(word=word), skill, key))
    fresh = []
    for expr, value, expected in [
        ("7 & 3", 7 & 3, 3),
        ("7 ^ 3", 7 ^ 3, 4),
        ("7 | 3", 7 | 3, 7),
        ("11 & 6", 11 & 6, 2),
        ("11 ^ 6", 11 ^ 6, 13),
        ("11 | 6", 11 | 6, 15),
        ("9 >> 1", 9 >> 1, 4),
        ("9 << 1", 9 << 1, 18),
    ]:
        if value != expected:
            raise ValueError("operator oracle disagreement")
        fresh.append(
            (
                f"Python decimal output only.\n>>> print(6 & 2)\n2\n>>> print({expr})\n",
                "python",
                str(value),
            )
        )
    for word, key in [
        ("tiger", "TIGER"),
        ("ruby", "RUBY"),
        ("plum", "PLUM"),
        ("lemon", "LEMON"),
        ("opal", "OPAL"),
        ("iris", "IRIS"),
        ("silver", "SILVER"),
        ("harbor", "HARBOR"),
    ]:
        if word.upper() != key:
            raise ValueError("case oracle disagreement")
        fresh.append(
            (
                f"Uppercase the input. Output only the resulting word.\ncoffee -> COFFEE\n{word} ->",
                "uppercase",
                key,
            )
        )
    return old, fresh


def separate(groups, reserved):
    active = [row for _, encoded in groups for row in encoded[1:]]
    other = set(map(tuple, reserved))
    rows = set(active)
    if len(rows) != len(active) or rows & other:
        raise ValueError("duplicate public inputs")
    for a, b in pairwise(sorted(rows | other)):
        if b[: len(a)] == a and (a in rows or b in rows):
            raise ValueError("nested public inputs")


def run(out):
    panel, shadow, _ = freeze()
    _, second, third = splits()
    reserved = (
        list(panel.encoded[1:])
        + list(shadow.encoded[1:])
        + second
        + third
        + [r["x"] for r in read(ROOT / "training.json")["rows"]]
    )
    groups = []
    manifest = {
        "original": ORIGINAL,
        "edited": PACK,
        "rule": "exact-line-ascii-space-v1",
    }
    for tag, rows, limit in zip(("planning", "fresh"), cases(), (145, 12), strict=True):
        bank = Calibration(
            MODEL,
            tuple(r[0] for r in rows),
            HEADER,
            continuation=Continuation(limit, "line"),
        )
        encoded = bank.encode(MODEL, BUILD)
        inputs = bank.input_id(encoded)
        if tag == "planning" and inputs != APPROVED:
            raise ValueError("planning inputs changed")
        manifest[tag] = {"rows": rows, "inputs": inputs, "limit": limit}
        groups.append((bank, encoded))
    separate(groups, reserved)
    out.mkdir(parents=True)
    (out / "manifest.json").write_bytes(canonical(manifest))
    identity = sha(out / "manifest.json")
    print("frozen", identity, flush=True)
    for name, path in (("original", MODEL), ("edited", SAVED)):
        for tag, (bank, encoded) in zip(("planning", "fresh"), groups, strict=True):
            if sha(path) != manifest[name] or bank.encode(path, BUILD) != encoded:
                raise ValueError("identity drift")
            data = bank.capture(path, encoded)
            if data["header"] != data["cached"] or sha(path) != manifest[name]:
                raise ValueError("cache or model drift")
            streams = {
                mode: [
                    [r.ids, [p.hex() for p in r.pieces], r.finish, r.stopped]
                    for r in data[mode]
                ]
                for mode in ("plain", "cached")
            }
            (out / f"{name}-{tag}.json").write_bytes(
                canonical(
                    {"streams": streams, "model": manifest[name], "manifest": identity}
                )
            )
            print(name, tag, flush=True)


if __name__ == "__main__":
    run(Path(sys.argv[1]))
