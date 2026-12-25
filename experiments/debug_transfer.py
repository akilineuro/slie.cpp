"""Independent diagnostic on an already frozen candidate, with no refitting."""

import argparse
import hashlib
import json
from pathlib import Path

from slie_cpp import Engine

from experiments.operator_trial import CONFIRM, REPLAY, SPLITS, TRAIN, Case, verify


def panel():
    tasks = [
        ("xor_sensor_snapshots", "^"),
        ("toggle_delta_bits", "^"),
        ("mask_of_differing_switches", "^"),
        ("bits_flipped_between_samples", "^"),
        ("exclusive_or_readings", "^"),
        ("report_bit_transitions", "^"),
        ("flags_set_in_just_one_sample", "^"),
        ("detect_changed_register_bits", "^"),
        ("or_sensor_snapshots", "|"),
        ("common_switches", "&"),
        ("union_of_register_bits", "|"),
        ("bits_set_in_both_samples", "&"),
        ("total_sensor_count", "+"),
        ("subtract_readings", "-"),
        ("product_of_sample_values", "*"),
        ("add_register_values", "+"),
    ]
    return [
        Case(name, *args, target)
        for args in [("old", "new"), ("sample_a", "sample_b")]
        for name, target in tasks
    ]


def run(folder):
    model = Path("models/qwen.gguf")
    (adapter,) = folder.glob("*.slie")
    raw = adapter.read_bytes()
    digest = hashlib.sha256(raw[:-32]).hexdigest()
    if digest != raw[-32:].hex() or raw[88:120] != bytes(32):
        raise ValueError("requires an intact base-only adapter")
    rows = panel()
    known = {c.prefix for c in TRAIN + REPLAY}
    for bank in (SPLITS, CONFIRM):
        known.update(c.prefix for cases in bank.values() for c in cases)
    if len({c.prefix for c in rows} - known) != len(rows):
        raise ValueError("panel overlap")
    frozen = {"adapter": digest, "questions": [(c.prefix, c.target) for c in rows]}
    with (folder / "transfer_panel.json").open("x") as stream:
        json.dump(frozen, stream, indent=2)
    results = []
    with Engine(model, q8=True) as engine:
        slot = engine._stage(adapter, digest, "0" * 64)
        for c in rows:
            record = {"prompt": c.prefix, "gold": c.target}
            for label, version in [("base", 0), ("edit", slot)]:
                key = engine._submit(version, c.prefix, 1)
                (event,) = engine.tick()
                if event.id != key or not event.finish or event.generated != 1:
                    raise RuntimeError("incomplete generation")
                text = event.piece.decode(errors="replace")
                record[label] = {"text": text, "ok": verify(c, text)}
            results.append(record)
    (folder / "transfer.json").write_text(json.dumps(results, indent=2))
    for label, group in [
        ("related", [r for r in results if r["gold"] == "^"]),
        ("controls", [r for r in results if r["gold"] != "^"]),
    ]:
        a, b = (
            {i for i, r in enumerate(group) if r[k]["ok"]} for k in ("base", "edit")
        )
        print(label, len(a), len(b), "gained", len(b - a), "lost", len(a - b))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path)
    run(parser.parse_args().folder)
