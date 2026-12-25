"""Local synthetic probes. No source text, uploaded tests or user token IDs."""
from enum import Enum
import operator
import subprocess
import re

from .bit_witness import check as check_expression


class BitSkill(Enum):
    EXCLUSIVE = "exclusive"
    OVERLAP = "overlap"
    UNION = "union"


# Fixed curriculum. Only the enum crosses from a reviewed observation.
_LESSONS = {
    BitSkill.EXCLUSIVE: ("the non-overlapping parts", "^"),
    BitSkill.OVERLAP: ("only the overlap", "&"),
    BitSkill.UNION: ("the union", "|"),
}
_OPS = {"&": operator.and_, "^": operator.xor, "|": operator.or_}


def _oracle(skill, a, b):
    # Count presence per bit independently of the proposed binary operator.
    result = 0
    for place in (1, 2, 4, 8):
        count = (a // place) % 2 + (b // place) % 2
        keep = {BitSkill.EXCLUSIVE: count == 1, BitSkill.OVERLAP: count == 2,
                BitSkill.UNION: count > 0}[skill]
        if keep:
            result += place
    return result


def _verify(skill, proposed, observed):
    failures = 0
    for a in range(16):
        for b in range(16):
            expected = _oracle(skill, a, b)
            if _OPS[proposed](a, b) != expected:
                raise ValueError("invalid synthetic solution")
            failures += _OPS[observed](a, b) != expected
    if not failures:
        raise ValueError("no reproduced error")


def _run(args, payload=None):
    result = subprocess.run(args, input=payload, stdout=subprocess.PIPE,
                            stderr=subprocess.DEVNULL, timeout=30, check=True)
    return result.stdout


_SNAPSHOTS = {
    BitSkill.EXCLUSIVE: "whose values changed",
    BitSkill.OVERLAP: "set in both snapshots",
    BitSkill.UNION: "set in at least one snapshot",
}


def _snapshot_failure(proposed,answer):
    # Restrict the alphabet before parsing. Comments and control characters
    # cannot conceal additional content. The AST checker never executes code.
    if len(answer)>512 or not re.fullmatch(rb"[a-zA-Z0-9_ ()&|^~]+",answer):
        raise ValueError("unsupported synthetic completion")
    task = (proposed,"audit_bits","earlier","later")
    verdict = check_expression(task,answer+b"\n")
    if verdict.status=="equivalent":
        raise ValueError("no reproduced error")
    if verdict.status!="wrong" or verdict.witness is None:
        raise ValueError("unsupported synthetic completion")
    a,b,correct,wrong = verdict.witness
    if correct==wrong or _OPS[proposed](a,b)!=correct:
        raise ValueError("inconsistent synthetic witness")


def _probe(skill, cli, model, check, *, snapshots=False):
    description, proposed = _LESSONS[skill]
    if snapshots:
        prompt = ("def audit_bits(earlier, later):\n"
                  f'    """Given integer snapshots, mark the bits {_SNAPSHOTS[skill]}."""\n'
                  "    return")
        target = prompt + f" earlier {proposed} later\n"
    else:
        prompt = ("def mask_quail(incoming_mask, outgoing_mask):\n"
                  f'    """Return an integer representing {description} of the two bit sets."""\n'
                  "    return")
        target = prompt + f" incoming_mask {proposed} outgoing_mask\n"
    answers = {f" incoming_mask {op} outgoing_mask".encode(): op for op in _OPS}
    observed = []
    for _ in range(2):
        check()
        raw = _run([cli, "generate", model, prompt, "--temperature", "0", "--max-tokens", "16" if snapshots else "10"])
        answer, newline, _ = raw.partition(b"\n")
        if not newline or (not snapshots and answer not in answers):
            raise ValueError("unsupported synthetic completion")
        if snapshots:
            _snapshot_failure(proposed,answer)
        observed.append(answer)
    if observed[0] != observed[1]:
        raise ValueError("unstable synthetic completion")
    if not snapshots:
        _verify(skill, proposed, answers[observed[0]])
    payload = "".join(text.encode().hex() + "\n" for text in (prompt, target)).encode()
    check()
    rows = _run([cli, "tokenize-batch", model], payload).splitlines()
    if len(rows) != 2:
        raise ValueError("invalid synthetic token count")
    prefix, full = (tuple(map(int, row.split())) for row in rows)
    if not prefix or len(full) <= len(prefix) or full[:len(prefix)] != prefix:
        raise ValueError("invalid synthetic token boundary")
    return len(prefix), full
