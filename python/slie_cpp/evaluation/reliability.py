"""Independent checks for repeated option orders and short response format."""

import re
import unicodedata

from .public import render_choice


def canonical(text):
    return " ".join(unicodedata.normalize("NFKC", text).casefold().split())


def rotations(source, identity, stem, choices, answer):
    n = len(choices)
    if len({canonical(s) for s in choices}) != n or any(
        not canonical(s) for s in choices
    ):
        raise ValueError("ambiguous options")
    for shift in range(n):
        options = choices[shift:] + choices[:shift]
        case = render_choice(source, stem, options, (answer - shift) % n)
        yield dict(
            case, id=f"{identity}/{shift}", item=identity, shift=shift, options=options
        )


class Separation:
    def __init__(self, blocked_text, blocked_ids):
        self.known = {canonical(text) for text in blocked_text}
        self.tokens = {tuple(x) for x in blocked_ids}
        self.seen = set()

    def check(self, case, ids):
        name = canonical(case["prompt"])
        if (
            not name
            or name in self.known
            or not ids
            or tuple(ids) in self.tokens
            or case["id"] in self.seen
        ):
            raise ValueError("overlap or invalid prompt: " + case["id"])
        self.known.add(name)
        self.tokens.add(tuple(ids))
        self.seen.add(case["id"])


def order_result(group):
    """Return one decision per semantic item, with separate logit diagnostics."""
    first = group[0][0]
    letters = first["letters"]
    n = len(letters)
    if len(group) != n or letters != "ABCDE"[:n] or not 2 <= n <= 5:
        raise ValueError("incomplete option cycle")
    options = first["options"]
    if len(options) != n or len(set(map(canonical, options))) != n:
        raise ValueError("ambiguous options")
    key = letters.index(first["gold"])
    picked = []
    responses = []
    scores = [0.0] * n
    for i, (case, answer) in enumerate(group):
        if (
            case["item"] != first["item"]
            or case["shift"] != i
            or case["letters"] != letters
            or case["options"] != options[i:] + options[:i]
            or case["gold"] != letters[(key - i) % n]
        ):
            raise ValueError("inconsistent rotation or answer key")
        response = answer["text"].strip()
        responses.append(response if response in list(letters) else None)
        picked.append((letters.index(response) + i) % n if responses[-1] else None)
        for j in range(n):
            scores[(j + i) % n] += answer["logits"][j] / n
    valid = None not in picked
    # Every semantic option occupied each letter exactly once. Constant letter
    # offsets cancel in the mean. This diagnostic never changes a completion.
    best = max(scores)
    tied = scores.count(best) > 1
    return {
        "item": first["item"],
        "gold": key,
        "letters": responses,
        "picked": picked,
        "correct": sum(p == key for p in picked),
        "all_correct": all(p == key for p in picked),
        "same_letter": valid and len(set(responses)) == 1,
        "stable_choice": valid and len(set(picked)) == 1,
        "invalid": responses.count(None),
        "balanced_scores": scores,
        "balanced_correct": not tied and scores.index(best) == key,
        "tie": tied,
    }


def extract_value(question, first):
    """Allow a complete declarative restatement of the subject, never a suffix alone."""
    question = question.removesuffix(" Give only the short answer.").rstrip("?.")
    subject = re.sub(
        r"^(?:what is|which is|give|return only|list) ",
        "",
        question,
        flags=re.IGNORECASE,
    )
    subjects = [subject, re.sub(r"^the ", "", subject, flags=re.IGNORECASE)]
    verbs = ["is"]
    translation = re.fullmatch(r"Translate (\w+) '([^']+)' into English", question)
    if translation:
        language, word = translation.groups()
        subjects = [f"{language} word '{word}'", f'{language} word "{word}"']
        verbs = ["translates to English as", "means"]
    prefixes = ["the answer is ", "it is ", "answer: "]
    prefixes.extend(
        article + s + " " + v + " "
        for article in ("", "the ")
        for s in subjects
        if s
        for v in verbs
    )
    for prefix in prefixes:
        if first[: len(prefix)].casefold() == prefix.casefold():
            first = first[len(prefix) :]
            break
    value = re.sub(r"^(?:a|an|the) ", "", first, flags=re.IGNORECASE)
    if len(value) >= 2 and value[0] == value[-1] and value[0] in ("'", '"'):
        value = value[1:-1]
    return value


def written_result(case, text, strict):
    """Conservative auxiliary grading. No substring or fuzzy answer matching."""
    first = text.partition("\n")[0].strip().rstrip(".")
    answers = case["gold"].split("|")
    case_sensitive = case["field"] == "code"

    def norm(s):
        return s if case_sensitive else canonical(s)

    keys = set(map(norm, answers))
    bare = norm(first) in keys
    value = extract_value(case.get("prompt", ""), first)
    content = strict or bare or norm(value) in keys
    return {
        "strict": strict,
        "content": content,
        "wrapper_only": content and not strict,
        "single_word": len(first.split()) == 1,
        "text": text,
    }


def summarize(cases, answers, score):
    from collections import Counter, defaultdict

    from .engine import evaluate

    groups = defaultdict(list)
    written = defaultdict(dict)
    strict = evaluate(cases, answers, score)
    for c, a, result in zip(cases, answers, strict, strict=True):
        if c["kind"] == "choice":
            groups[c["item"]].append((c, a))
        else:
            if c["form"] in written[c["item"]]:
                raise ValueError("duplicate wording")
            written[c["item"]][c["form"]] = written_result(
                c, a["text"], result["correct"]
            )
    if (
        not groups
        or not written
        or any(set(pair) != {"brief", "plain"} for pair in written.values())
    ):
        raise ValueError("incomplete panel")
    choice = {k: order_result(v) for k, v in groups.items()}
    totals = {
        name: sum(item[name] for item in choice.values())
        for name in [
            "correct",
            "all_correct",
            "stable_choice",
            "same_letter",
            "invalid",
            "balanced_correct",
            "tie",
        ]
    }
    totals.update(
        items=len(choice),
        orders=sum(map(len, groups.values())),
        letter_counts=dict(
            Counter(l or "invalid" for item in choice.values() for l in item["letters"])
        ),
        chance_balanced=sum(1 / len(g) for g in groups.values()),
    )
    for form in ("plain", "brief"):
        totals[form] = {
            name: sum(pair[form][name] for pair in written.values())
            for name in ("strict", "content", "wrapper_only", "single_word")
        }
    totals["both_written"] = sum(
        all(a["strict"] for a in pair.values()) for pair in written.values()
    )
    return {"summary": totals, "choice": choice, "written": written, "strict": strict}


def paired(before, after):
    def flags(report):
        rows = {r["id"]: r["correct"] for r in report["strict"]}
        return {
            "strict": rows,
            "written_content": {
                f"{k}/{form}": v["content"]
                for k, forms in report["written"].items()
                for form, v in forms.items()
            },
            **{
                name: {k: v[name] for k, v in report["choice"].items()}
                for name in ("all_correct", "balanced_correct")
            },
            "both_written": {
                k: all(r["strict"] for r in v.values())
                for k, v in report["written"].items()
            },
        }

    a, b = flags(before), flags(after)
    result = {}
    for name, values in a.items():
        if values.keys() != b[name].keys():
            raise ValueError("unpaired evaluation")
        result[name] = {
            "lost": [k for k, v in values.items() if v and not b[name][k]],
            "gained": [k for k, v in values.items() if not v and b[name][k]],
        }
    return result
