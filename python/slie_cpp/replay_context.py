"""Protect approved local replay decisions under the same public header used in evaluation."""
from dataclasses import dataclass, field
from itertools import pairwise

from .calibration import Calibration, Continuation
from .evaluation.engine import sha
from .secret_exclusion import excluded_bytes
from .sequence_targets import _MAX_DECISIONS, _MAX_PREFIX_TOKENS, _prefix_cost


class ReplayInfeasible(PermissionError):
    """Authorized replay cannot meet the guard contract on this parent."""


def _roots(assessment, encoded, plain, reserved, rows):
    n = len(plain)
    if encoded[1:n+1] != plain:
        raise PermissionError("noncanonical replay prompt")
    prefixed = encoded[n+1:]
    frozen = assessment.encoded
    size = len(assessment.targets)
    paired = {frozen[i+1]: frozen[i+1+size]
              for i,(group,_,_) in enumerate(assessment.targets) if group=="repair"}
    forbidden = set(reserved) | {tuple(row["x"]) for row in rows}
    other = set(frozen[1:])
    for prompt, prefix in zip(plain, prefixed, strict=True):
        if prompt in paired:
            if paired[prompt] != prefix:
                raise PermissionError("wrong replay context")
            other.remove(prefix)
    forbidden.update(other)
    roots = set(prefixed)
    if len(roots)!=n or roots & forbidden:
        raise PermissionError("overlapping replay context")
    for a,b in pairwise(sorted(roots | forbidden)):
        if (a in roots or b in roots) and b[:len(a)] == a:
            raise PermissionError("nested replay context")
    return prefixed


def _tokens(response, complete):
    return response.ids if complete else (response[0],)


def _matched(answer, actual):
    for index, (target, winner) in enumerate(zip(answer,actual)):
        if target != winner:
            return index
    return min(len(answer),len(actual))


@dataclass(frozen=True)
class ReplayContext:
    bank: Calibration = field(repr=False)
    encoded: tuple = field(repr=False)
    targets: tuple = field(repr=False)
    plain_lengths: tuple
    protected: tuple

    @classmethod
    def prepare(cls, engine, model, digest, build, records, assessment, reserved, rows, authorize):
        authorize()
        # A verified plain repair can already be correct with the header.
        # Treat that context as a guard, never as an additional repair.
        approved = tuple(records)
        if not approved or len(approved)>_MAX_DECISIONS:
            raise ReplayInfeasible("invalid replay size")
        plain = tuple(r.ids[:r.first] for r in approved)
        targets = tuple(r.ids[r.first:] for r in approved)
        lengths = set(map(len,targets))
        policy = None
        if lengths != {1}:
            if min(lengths)<2 or not assessment.completion or max(lengths)>assessment.completion.max_tokens:
                raise ValueError("invalid replay continuation")
            policy = Continuation(max(lengths), assessment.completion.stop)
        header = assessment.bank.header
        prompts = []
        for ids, answer in zip(plain, targets, strict=True):
            authorize()
            try:
                text = engine.repair_bytes(ids).decode("utf-8")
                target = engine.repair_bytes(answer)
            except Exception:
                raise PermissionError("replay decoding unavailable") from None
            if not text or not target or excluded_bytes((header+text).encode(),target):
                raise PermissionError("replay context excluded")
            prompts.append(text)
        bank = Calibration(model, tuple(prompts), header, assessment.bank.slots, policy)
        authorize()
        if sha(model)!=digest:
            raise PermissionError("wrong replay parent")
        encoded = bank.encode(model,build)
        roots = _roots(assessment,encoded,plain,reserved,rows)
        cost = sum(_prefix_cost(len(x),len(y)) for x,y in zip(roots,targets,strict=True))
        if (sum(map(len,targets))+len(rows)>_MAX_DECISIONS
                or cost+sum(len(r["x"]) for r in rows)>_MAX_PREFIX_TOKENS):
            raise ReplayInfeasible("paired replay exceeds decision budget")
        authorize()
        raw = bank.capture(model,encoded,authorize)
        authorize()
        if sha(model)!=digest:
            raise PermissionError("changed replay parent")
        if raw["header"] != raw["cached"]:
            raise ReplayInfeasible("parent cache mismatch")
        protected, plain_lengths = [], []
        for record,answer,base,cached in zip(approved,targets,raw["plain"],raw["cached"],strict=True):
            plain_length = _matched(answer,_tokens(base,policy))
            if (plain_length == len(answer)) != record.replay_only or (
                    policy and record.replay_only and not base.stopped):
                raise ReplayInfeasible("unverified plain replay")
            plain_lengths.append(plain_length)
            length = _matched(answer,_tokens(cached,policy))
            if policy and length == len(answer) and not cached.stopped:
                raise ReplayInfeasible("inconsistent replay stop")
            protected.append(length)
        return cls(bank,encoded,targets,tuple(plain_lengths),tuple(protected))

    def rows(self):
        roots = self.encoded[1+len(self.targets):]
        return [dict(x=list(root+answer[:i]),target=answer[i],repair=False,guard="confidence")
                for root,answer,n in zip(roots,self.targets,self.protected,strict=True)
                for i in range(n)]

    def review(self, model, digest, build, authorize):
        authorize()
        if sha(model)!=digest or self.bank.encode(model,build)!=self.encoded:
            raise PermissionError("replay candidate or tokenizer changed")
        authorize()
        raw = self.bank.capture(model,self.encoded,authorize)
        authorize()
        if sha(model)!=digest:
            raise PermissionError("replay candidate changed")
        policy = self.bank.continuation
        losses = dict(plain=0,cached=0)
        mismatches = 0
        for answer,p,n,plain,cached,header in zip(self.targets,self.plain_lengths,self.protected,raw["plain"],
                                               raw["cached"],raw["header"],strict=True):
            mismatches += int(cached!=header)
            for mode,response,required in (("plain",plain,p),("cached",cached,n)):
                if (_matched(answer,_tokens(response,policy)) < required
                        or (policy and required==len(answer) and not response.stopped)):
                    losses[mode] += 1
        cached_only = sum(p<len(y) and n==len(y) for p,n,y in
                          zip(self.plain_lengths,self.protected,self.targets,strict=True))
        return dict(count=len(self.targets), protected_tokens=sum(self.protected), cached_only=cached_only,
                    full_cached=sum(n==len(y) for n,y in zip(self.protected,self.targets,strict=True)),
                    cache_mismatches=mismatches,losses=losses,
                    passed=not mismatches and not any(losses.values()))
