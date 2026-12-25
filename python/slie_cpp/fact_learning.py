"""Host-only, revocable authority for learning immutable public integer facts."""

import re
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path

from .deployment import Repair
from .evaluation.engine import sha
from .intake import _run
from .knowledge import Revision
from .learning_runtime import PublicTask
from .public_batch import prepare
from .secret_exclusion import excluded
from .semantic_intake import IntegerVerdict


@dataclass(frozen=True, eq=False)
class FactGrant:
    revision: Revision = field(repr=False)
    task: PublicTask = field(repr=False)
    parent: str


@contextmanager
def _fact_parent(deployment, parent):
    """Caller holds the deployment lock. Pin the serving slot only for metadata checks."""
    from .checkpoints import CheckpointPair

    source = deployment.workers[0].engine
    if not isinstance(source, CheckpointPair):
        yield (id(source),)
        return
    with source._lock:
        source._check()
        if source._live.digest != parent or source._live.failed:
            raise PermissionError("inactive fact checkpoint")
        yield (id(source), source._switches, source._rollbacks)


def approve(
    deployment,
    model,
    build,
    revision,
    prompt,
    *,
    scope,
    parent,
    max_tokens,
    public=False,
    redacted=False,
    immutable=False,
    weight_consent=False,
):
    """Issue a local grant only for the exact value and host-approved prompt."""
    (grant,) = approve_many(
        deployment,
        model,
        build,
        ((revision, prompt),),
        scope=scope,
        parent=parent,
        max_tokens=max_tokens,
        public=public,
        redacted=redacted,
        immutable=immutable,
        weight_consent=weight_consent,
    )
    return grant


def approve_many(
    deployment,
    model,
    build,
    lessons,
    *,
    scope,
    parent,
    max_tokens,
    public=False,
    redacted=False,
    immutable=False,
    weight_consent=False,
):
    """Atomically approve the exact (revision, prompt) pairs after one tokenizer pass."""
    d = deployment
    if (
        type(lessons) is not tuple
        or not 1 <= len(lessons) <= 128
        or any(
            type(pair) is not tuple
            or len(pair) != 2
            or type(pair[0]) is not Revision
            or type(pair[1]) is not str
            or not 0 < len(pair[1].encode()) <= 65536
            for pair in lessons
        )
        or type(max_tokens) is not int
        or not 2 <= max_tokens <= 256
        or public is not True
        or redacted is not True
        or immutable is not True
        or weight_consent is not True
    ):
        raise PermissionError("explicit public immutable weight authority required")
    prompts = {prompt for _, prompt in lessons}

    def current():
        d._constant_scope(scope)
        d._purge()
        if (
            d._shared
            or d._mode != "auto"
            or d._paused
            or any(d._constants.live.get(r.name) is not r for r, _ in lessons)
            or len(d._fact_grants) + len(lessons) > d._max_records
            or len(prompts) != len(lessons)
            or any(g.parent == parent and g.task.prompt in prompts for g in d._fact_grants)
        ):
            raise PermissionError("unavailable fact authority or duplicate prompt")

    with d._lock:
        current()
        with _fact_parent(d, parent) as slot:
            stamp = d._revision, slot
    payload = bytearray()
    for revision, prompt in lessons:
        answer = str(revision.value) + "\n"
        if excluded(prompt, answer.encode()):
            raise PermissionError("public lesson excluded")
        for text in (prompt, prompt + answer):
            payload.extend((text.encode().hex() + "\n").encode())
        if len(payload) > 2 << 20:
            raise ValueError("fact approval exceeds tokenizer batch")
    if sha(model) != parent:
        raise PermissionError("unexpected fact parent")
    rows = _run(
        [Path(build) / "slie", "tokenize-batch", model], bytes(payload)
    ).splitlines()
    grants = []
    for (revision, prompt), a, b in zip(lessons, rows[::2], rows[1::2], strict=True):
        prefix, full = (tuple(map(int, row.split())) for row in (a, b))
        expires = min(item.expires for item in revision.evidence)
        task = PublicTask(
            prompt, max_tokens, expires, True, scope, (len(prefix), *full)
        )
        if (
            not task.authorized_for(scope)
            or full[: len(prefix)] != prefix
            or not 2 <= len(full) - len(prefix) <= max_tokens
        ):
            raise PermissionError("invalid fact target")
        grants.append(FactGrant(revision, task, parent))
    if sha(model) != parent:
        raise PermissionError("changed fact parent")
    with d._lock:
        current()
        with _fact_parent(d, parent) as slot:
            if stamp != (d._revision, slot):
                raise PermissionError("changed fact policy or checkpoint")
            d._fact_grants.update(grants)
            for _ in grants:
                d._log("fact-grant")
    return tuple(grants)


def withdraw(deployment, grant):
    """Remove only weight authority, leaving the separately approved context intact."""
    with deployment._lock:
        if grant not in deployment._fact_grants:
            return False
        deployment._fact_grants.remove(grant)
        deployment._purge()
        deployment._log("fact-withdraw")
        return True


def prepare_facts(
    deployment,
    model,
    build,
    grants,
    *,
    parent,
    reproduce,
    original_model=None,
    skill_policy=None,
):
    """Only the public prompt is passed to independent generation."""
    d = deployment
    if (
        not callable(reproduce)
        or type(grants) is not tuple
        or not 1 <= len(grants) <= 128
        or any(type(g) is not FactGrant for g in grants)
    ):
        raise ValueError("invalid grant bank")
    bound = {g.task: g for g in grants}
    if len(bound) != len(grants):
        raise ValueError("duplicate fact tasks")

    def authorize(task, source):
        with d._lock:
            d._purge()
            try:
                with _fact_parent(d, parent):
                    grant = bound.get(task)
            except PermissionError:
                return False
            return (
                grant in d._fact_grants
                and grant.parent == source == parent
                and d._mode == "auto"
                and not d._paused
            )

    def check(task, output):
        line, stop, _ = output.partition(b"\n")
        if not stop or not re.fullmatch(rb" *[0-9]{1,10} *", line):
            return None
        return IntegerVerdict(bound[task].revision.value, int(line))

    def generate(task, source):
        return reproduce(task.prompt, task.max_tokens, source)

    batch = prepare(
        model,
        build,
        tuple(bound),
        scope=d._scope,
        parent=parent,
        authorize=authorize,
        reproduce=generate,
        original_model=original_model,
        skill_policy=skill_policy,
        check=check,
    )

    def verify(task, output, source):
        if not authorize(task, source):
            return None
        result = check(task, output)
        if result is None:
            return None
        return Repair(
            d._scope,
            task.expires,
            task.canonical[0],
            task.canonical[1:],
            consent=True,
            redacted=True,
            reproduced=True,
            verified=True,
            replay_only=result.expected == result.observed,
            fact_grant=bound[task],
        )

    return batch, verify
