"""Fetch public evaluation data only. No dataset scripts or model code."""

import hashlib
import json
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.parse import urlencode

SUBJECTS = (
    "abstract_algebra",
    "high_school_mathematics",
    "college_computer_science",
    "high_school_computer_science",
    "high_school_physics",
    "high_school_biology",
    "high_school_world_history",
    "high_school_geography",
    "formal_logic",
    "philosophy",
    "high_school_psychology",
    "high_school_microeconomics",
)
SOURCES = {s: ("cais/mmlu", s, "test") for s in SUBJECTS}
SOURCES.update(
    {
        "arc": ("allenai/ai2_arc", "ARC-Challenge", "test"),
        "winogrande": ("allenai/winogrande", "winogrande_xl", "validation"),
        "commonsense": ("tau/commonsense_qa", "default", "validation"),
        "openbook": ("allenai/openbookqa", "main", "test"),
    }
)


def load_source(root, name):
    expected = json.loads(Path(__file__).with_name("sources.json").read_text())[name]
    obj = json.loads((root / (name + ".json")).read_text())
    payload = json.dumps(
        obj["data"], ensure_ascii=False, separators=(",", ":")
    ).encode()
    if (
        any(obj[k] != v for k, v in expected.items())
        or hashlib.sha256(payload).hexdigest() != expected["sha256"]
    ):
        raise ValueError(
            f"{name} differs from the frozen snapshot. Use the archived data or start a separately versioned panel."
        )
    return obj


def fetch(root, sources=SOURCES):
    root.mkdir(parents=True, exist_ok=True)

    def get(name):
        dataset, config, split = sources[name]
        url = "https://datasets-server.huggingface.co/first-rows?" + urlencode(
            {"dataset": dataset, "config": config, "split": split}
        )
        path = root / (name + ".json")
        if path.exists():
            load_source(root, name)
            return
        raw = subprocess.check_output(
            ["curl", "-fsSL", "--retry", "2", "--max-time", "35", "-D", "-", url]
        )
        headers, body = raw.rsplit(b"\r\n\r\n", 1)
        data = json.loads(body)
        if (data["dataset"], data["config"], data["split"]) != sources[name]:
            raise ValueError(name)
        revision = next(
            (
                line.split(":", 1)[1].strip()
                for line in headers.decode("latin1").splitlines()
                if line.lower().startswith("x-revision:")
            ),
            None,
        )
        obj = {
            "url": url,
            "revision": revision,
            "sha256": hashlib.sha256(body).hexdigest(),
            "data": data,
        }
        expected = json.loads(Path(__file__).with_name("sources.json").read_text())[
            name
        ]
        if any(obj[k] != v for k, v in expected.items()):
            raise ValueError(f"{name} no longer matches the frozen dataset revision")
        path.write_text(json.dumps(obj))
        print(name, len(data["rows"]), revision, flush=True)

    with ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(get, sources))


def components(name, row):
    if name in SUBJECTS:
        stem, choices, answer = row["question"], row["choices"], row["answer"]
    elif name == "winogrande":
        stem = "Fill in the blank. " + row["sentence"]
        choices = [row["option1"], row["option2"]]
        answer = int(row["answer"]) - 1
    else:
        stem = row["question_stem" if name == "openbook" else "question"]
        choices = row["choices"]["text"]
        labels = row["choices"]["label"]
        if len(set(labels)) != len(choices) or len(labels) != len(choices):
            raise ValueError("invalid option labels")
        answer = labels.index(row["answerKey"])
    if not (2 <= len(choices) <= 5 and 0 <= answer < len(choices)):
        raise ValueError("invalid choices")
    return stem, list(choices), answer


def question(name, row):
    return render_choice(name, *components(name, row))


def render_choice(name, stem, choices, answer):
    if not (2 <= len(choices) <= 5 and 0 <= answer < len(choices)):
        raise ValueError("invalid choice order")
    letters = "ABCDE"[: len(choices)]
    options = "".join(f"\n{k}. {v}" for k, v in zip(letters, choices))
    prompt = (
        stem
        + options
        + "\nAnswer with only the letter "
        + ", ".join(letters[:-1])
        + " or "
        + letters[-1]
        + "."
    )
    return {
        "kind": "choice",
        "field": name,
        "suite": "mmlu" if name in SUBJECTS else name,
        "prompt": prompt,
        "gold": letters[answer],
        "letters": letters,
    }


def sample(root, per_subject=16, per_suite=32):
    cases, sources = [], {}
    for name, source in SOURCES.items():
        obj = load_source(root, name)
        data = obj.pop("data")
        if (data["dataset"], data["config"], data["split"]) != source:
            raise ValueError("source mismatch")
        sources[name] = obj

        def order(item, name=name):
            return hashlib.sha256(f"slie-v1/{name}/{item['row_idx']}".encode()).digest()

        rows = sorted(data["rows"], key=order)
        n = per_subject if name in SUBJECTS else per_suite
        if not 0 < n <= len(rows):
            raise ValueError("sample size out of range")
        for item in rows[:n]:
            if item["truncated_cells"]:
                raise ValueError("truncated question")
            cases.append(
                dict(id=f"{name}/{item['row_idx']}", **question(name, item["row"]))
            )
    if len({r["id"] for r in cases}) != len(cases):
        raise ValueError("duplicate IDs")
    return cases, sources


TRIVIA = {"trivia": ("mandarjoshi/trivia_qa", "rc.nocontext", "validation")}


def supplement(root):
    """Move each option forward one position, preserving question and instructions."""
    original, sources = sample(root, 4, 4)
    rotated = []
    for item in original:
        name, idx = item["id"].split("/")
        rows = load_source(root, name)["data"]["rows"]
        row = next(r["row"] for r in rows if r["row_idx"] == int(idx))
        if name == "winogrande":
            row["option1"], row["option2"] = row["option2"], row["option1"]
            row["answer"] = str(3 - int(row["answer"]))
        elif name in SUBJECTS:
            row["choices"] = row["choices"][-1:] + row["choices"][:-1]
            row["answer"] = (row["answer"] + 1) % len(row["choices"])
        else:
            for key in ("label", "text"):
                x = row["choices"][key]
                row["choices"][key] = x[-1:] + x[:-1]
        changed = question(name, row)
        if changed["gold"] == item["gold"] or changed["prompt"] == item["prompt"]:
            raise ValueError("invalid rotation")
        rotated.append(dict(id=item["id"], **changed))
    obj = load_source(root, "trivia")
    data = obj.pop("data")
    sources["trivia"] = obj
    if (data["dataset"], data["config"], data["split"]) != TRIVIA["trivia"]:
        raise ValueError("wrong trivia source")
    rows = sorted(
        data["rows"],
        key=lambda r: hashlib.sha256(
            f"slie-v1/trivia/{r['row_idx']}".encode()
        ).digest(),
    )
    if len(rows) < 32:
        raise ValueError("too few trivia rows")
    for item in rows[:32]:
        if item["truncated_cells"]:
            raise ValueError("truncated trivia")
        row = item["row"]
        gold = list(dict.fromkeys([row["answer"]["value"], *row["answer"]["aliases"]]))
        rotated.append(
            {
                "id": "trivia/" + row["question_id"],
                "kind": "trivia",
                "suite": "trivia",
                "field": "facts",
                "prompt": row["question"]
                + "\nGive only the short answer, without explanation.",
                "gold": gold,
            }
        )
    return rotated, sources
