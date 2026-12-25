"""Independent, read-only evaluation after all proposal and control hashes freeze."""

import sys
import tempfile
from pathlib import Path

from slie_cpp import Engine
from slie_cpp.calibration import Calibration, Continuation
from slie_cpp.evaluation.checkpoint import Assessment, Completion, eligible, paired

from experiments.ancestor_trial import HEADER, tokenize
from experiments.checkpoint_panel import panels
from experiments.operator_trial import verify
from experiments.profile_trial import BANK
from experiments.window_revision import (
    BUILD,
    FOLDERS,
    MODEL,
    export,
    planning,
    read,
    save,
    sha,
)


def banks(plan):
    p = tuple(
        pattern.format(word=w)
        for _, pattern, words in BANK
        for w in words.split()[1::3]
    )
    reference = read(Path("runs/readiness-06/native.json"))
    bank = Calibration(MODEL, p, HEADER, continuation=Continuation(145, "line"))
    encoded = bank.encode(MODEL, BUILD)
    if bank.input_id(encoded) != reference["confirmation"]["inputs"]:
        raise ValueError("wrong independent calibration bank")
    groups = {}
    answers = []
    for name, cases in panels().items():
        groups[name] = []
        for c in cases:
            operator = " " + c.target
            assert verify(c, operator)
            root, end = tokenize([c.prefix, c.prefix + operator])
            assert root == end[:-1]
            groups[name].append((c.prefix, end[-1], operator.encode()))
            answers.append((operator + " " + c.right).encode())
    panel = Assessment.freeze(
        MODEL, BUILD, HEADER, groups, completion=Completion(tuple(answers), 3, "line")
    )
    assert len(panel.targets) == 40 and len(bank.prompts) == 32
    reserved = encoded[1:] + panel.encoded[1:]
    assert len(set(reserved)) == len(reserved)
    plan.bank.check_separation(reserved)
    repair = {
        panel.encoded[i + 1]
        for i, (name, _, _) in enumerate(panel.targets)
        if name == "repair"
    }
    for folder in FOLDERS.values():
        train = {tuple(row["x"]) for row in read(folder / "training.json")["rows"]}
        if train.intersection(reserved) != repair:
            raise ValueError("independent input overlap")
    return bank, encoded, panel


def batch(engine, items, hits, *, watch=(), first_scores=None):
    running = {}
    for i, text, length, limit in items:
        key = engine.submit(text, limit)
        running[key] = (i, length, limit, [])
    result = {}
    for _ in range(sum(length + limit + 2 for _, _, length, limit in items)):
        if not running:
            return result
        for e in engine.tick(watch=watch):
            i, length, limit, events = running[e.id]
            if (
                e.generated != len(events) + 1
                or e.generated > limit
                or e.prompt_tokens != length
                or e.cached_tokens != hits
                or e.finish not in (None, "stop", "length")
                or (e.finish == "stop" and e.piece)
                or (e.finish == "length" and e.generated != limit)
                or (e.finish is None and e.generated == limit)
            ):
                raise ValueError("bad native event")
            if not events and first_scores is not None:
                if len(e.logits) != len(watch) or i in first_scores:
                    raise ValueError("invalid first token scores")
                first_scores[i] = e.logits
            events.append((e.token, bytes(e.piece), e.finish))
            if e.finish or b"\n" in e.piece:
                if not e.finish and not engine.cancel(e.id):
                    raise ValueError("failed line stop")
                result[i] = tuple(events)
                del running[e.id]
    raise ValueError("unfinished capture")


def capture(
    path,
    digest,
    bank,
    encoded,
    panel,
    check,
    *,
    q8=True,
    coding_only=False,
    watch=(),
    first_scores=None,
    tokenizer_build=BUILD,
):
    check()
    if (
        sha(path) != digest
        or bank.encode(path, tokenizer_build) != encoded
        or panel.bank.encode(path, tokenizer_build) != panel.encoded
    ):
        raise ValueError("capture identity")
    streams = {}
    for mode in ("plain", "cached", "header"):
        header = "" if mode == "plain" else bank.header
        hits = len(encoded[0]) // 64 * 64 if mode == "cached" else 0
        items = []
        groups = (
            (bank.prompts, encoded, bank.continuation.max_tokens),
            (panel.bank.prompts, panel.encoded, panel.completion.max_tokens),
        )
        for prompts, rows, limit in groups[int(coding_only) :]:
            start = 1 + len(prompts) if header else 1
            items.extend(
                (len(items), header + p, len(rows[start + i]), limit)
                for i, p in enumerate(prompts)
            )
        with Engine(
            path,
            q8=q8,
            slots=8192,
            concurrency=16,
            public_prefix=header if hits else "",
        ) as engine:
            layout = engine.model_layout()
            if layout.cpu_q8 != q8 or not layout.cpu_fp32_kv:
                raise ValueError("wrong CPU precision or KV storage")
            if engine.stats()["resident"] != hits:
                raise ValueError("missing shared prefix")
            records = {}
            observed = {} if first_scores is not None else None
            for start in range(0, len(items), 16):
                check()
                records.update(
                    batch(
                        engine,
                        items[start : start + 16],
                        hits,
                        watch=watch,
                        first_scores=observed,
                    )
                )
            if first_scores is not None:
                first_scores[mode] = [observed[i] for i in range(len(items))]
            streams[mode] = [records[i] for i in range(len(items))]
    if sha(path) != digest or streams["cached"] != streams["header"]:
        raise ValueError("checkpoint changed or cached outputs disagree")
    return streams


def stopped(events):
    return events[-1][2] == "stop" or b"\n" in events[-1][1]


def grade(streams, bank, panel, *, coding_only=False):
    outcome = {"first": {}, "complete": {}}
    for mode, tag in (("plain", "plain"), ("catalog", "cached")):
        for result in outcome.values():
            result[mode] = {k: [] for k in ("repair", "held_out", "retention")}
        for events, (name, t, piece), expected in zip(
            streams[tag][0 if coding_only else len(bank.prompts) :],
            panel.targets,
            panel.completion.answers,
            strict=True,
        ):
            first = events[0][:2] == (t, piece)
            line = b"".join(p for _, p, _ in events).partition(b"\n")[0]
            outcome["first"][mode][name].append(first)
            outcome["complete"][mode][name].append(
                first and stopped(events) and line == expected
            )
    return outcome


def run(out, pin):
    if not __debug__ or sha(out / "frozen.json") != pin:
        raise ValueError("unverified manifest")
    manifest = read(out / "frozen.json")
    plan, check, models = planning()
    if (
        manifest["method"] != sha(out / "method.json")
        or manifest["planning"] != plan.input_id()
        or manifest["parent"] != models["A"]
        or set(manifest["arms"]) != set(FOLDERS)
    ):
        raise ValueError("wrong projection inputs")
    bank, encoded, panel = banks(plan)
    root = out / "evaluation"
    root.mkdir(exist_ok=True)
    protocol = {
        "frozen": pin,
        "assessment": sha_bytes(panel.manifest),
        "calibration": bank.input_id(encoded),
        "planning": plan.input_id(),
        "batch": 16,
    }
    if not (root / "protocol.json").exists():
        save(root / "protocol.json", protocol)
    if read(root / "protocol.json") != protocol:
        raise ValueError("changed evaluation")
    parent = capture(MODEL, models["A"], bank, encoded, panel, check)
    for mode, expected in read(Path("runs/readiness-06/native.json"))["lengths"][
        "original"
    ].items():
        assert [len(x) if stopped(x) else None for x in parent[mode][:32]] == expected
    baseline = grade(parent, bank, panel)
    if not (root / "original.json").exists():
        save(root / "original.json", baseline)
    if read(root / "original.json") != baseline:
        raise ValueError("changed baseline")
    print("baseline captured", flush=True)
    for arm, folder in FOLDERS.items():
        spec = manifest["arms"][arm]
        if spec["raw"] != models[arm] or sha(folder / "selection.json") != spec["mask"]:
            raise ValueError("archive changed")
        for kind in ("raw", "scaled", "projected"):
            target = root / f"{arm}-{kind}.json"
            digest = spec[kind] if kind == "raw" else spec[kind]["model"]
            if target.exists():
                assert read(target)["model"] == digest
                continue
            with tempfile.TemporaryDirectory(dir=out) as tmp:
                path = folder / "candidate.gguf"
                if kind != "raw":
                    path = Path(tmp) / "edit.gguf"
                    if export(out / arm / kind / "edits", path) != digest:
                        raise ValueError("changed sparse export")
                review = plan.review(MODEL, path, digest, BUILD, check)
                streams = capture(path, digest, bank, encoded, panel, check)
                scores = grade(streams, bank, panel)
                changes = {
                    m: sum(
                        a != b
                        for a, b in zip(parent[m][:32], streams[m][:32], strict=True)
                    )
                    for m in streams
                }
                cutoffs = {
                    m: sum(not stopped(t) for t in streams[m][:32]) for m in streams
                }
                ok = all(eligible(paired(baseline[k], scores[k])) for k in scores)
                save(
                    target,
                    {
                        "model": digest,
                        "planning": review,
                        "changes": changes,
                        "cutoffs": cutoffs,
                        "scores": scores,
                        "assessment_pass": ok,
                    },
                )
                print(
                    arm, kind, review["first"], review["later"], changes, ok, flush=True
                )
    assert sha(MODEL) == models["A"]


def sha_bytes(raw):
    import hashlib

    return hashlib.sha256(raw).hexdigest()


if __name__ == "__main__":
    run(Path(sys.argv[1]), sys.argv[2])
