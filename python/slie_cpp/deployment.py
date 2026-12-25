"""Trusted local operator controls. Never deserialize these objects from inference requests."""
from collections import deque
from contextlib import nullcontext
from .secret_exclusion import screen_repair
from concurrent.futures import ThreadPoolExecutor, wait
from dataclasses import dataclass, field, replace
from . import BusyError, _checkpoint_stamp
from .knowledge import _Constants
from .locality import ContractScope, contract_key
import hashlib
import math
import os
from pathlib import Path
import subprocess
import tempfile
from threading import RLock
import time
import uuid

BASE = "0" * 64
MODES = ("off", "observe", "manual", "assisted", "auto")


@dataclass(frozen=True)
class Repair:
    """Supplied by a trusted verifier after consent, redaction and independent tests."""
    scope: str
    expires: float
    first: int
    ids: tuple[int, ...] = field(repr=False)
    consent: bool = False
    redacted: bool = False
    reproduced: bool = False
    verified: bool = False
    shared_consent: bool = False
    replay_only: bool = False
    fact_grant: object | None = field(default=None, repr=False)
    checkpoint_parent: str | None = field(default=None, repr=False)


@dataclass(frozen=True)
class QualityProbe:
    """Trusted local greedy continuation. Compare raw bytes without executing output."""
    prompt: str
    max_tokens: int
    expected: bytes
    allow_extra_lf: bool = False
    alternatives: tuple[bytes, ...] = ()
    first_line: bool = False

    def __post_init__(self):
        if (type(self.prompt) is not str or not self.prompt or len(self.prompt.encode()) > 65536
                or type(self.max_tokens) is not int or not 1 <= self.max_tokens <= 256
                or type(self.expected) is not bytes or not 1 <= len(self.expected) <= 65536
                or type(self.allow_extra_lf) is not bool
                or type(self.first_line) is not bool
                or type(self.alternatives) is not tuple or len(self.alternatives)>15):
            raise ValueError("invalid quality probe")
        answers = (self.expected,*self.alternatives)
        if (any(type(a) is not bytes or not a for a in answers)
                or sum(map(len,answers))>65536 or len(set(answers))!=len(answers)
                or ((self.allow_extra_lf or self.first_line) and any(not a.endswith(b"\n") for a in answers))
                or (self.first_line and any(b"\n" in a[:-1] for a in answers))):
            raise ValueError("invalid quality answers")


@dataclass
class _Check:
    index: int = 0
    matched: int = 0
    remaining: tuple[bytes, ...] | None = None

    def accept(self, probe, piece, final):
        # Eliminate incompatible answers permanently, even across token splits.
        if self.remaining is None:
            self.remaining = (probe.expected,*probe.alternatives)
        end = self.matched + len(piece)
        def matches(answer):
            used = max(0,min(len(piece),len(answer)-self.matched))
            if used and not answer.startswith(piece[:used],self.matched):
                return False
            if used<len(piece) and (not probe.allow_extra_lf or piece[used:].strip(b"\n")):
                return False
            return not final or end>=len(answer)
        self.remaining = tuple(a for a in self.remaining if matches(a))
        self.matched = end
        return bool(self.remaining)


@dataclass
class _Suite:
    deadline_ns: int | None
    spacing: int
    resume_tick: int = 0
    submitted: int = 0
    running: dict[int, _Check] = field(default_factory=dict)

    @property
    def key(self):
        return next(iter(self.running),None)

    @property
    def index(self):
        return self.running[self.key].index if self.running else self.submitted

    def cancel(self,worker):
        for key in self.running:
            worker.engine.cancel(key)


@dataclass(frozen=True)
class Candidate:
    path: Path
    digest: str
    parent: str
    scope: str
    revision: int
    sources: tuple[str, ...]
    final_down: bool = False


@dataclass(frozen=True)
class Evidence:
    """Trusted independent evaluator measurements for this artifact and current parent."""
    digest: str
    parent: str
    scope: str
    expires: float
    held_out_count: int
    net_wins: int
    nll_gain: float
    retention_count: int
    lost_cases: int
    retention_nll_increase: float
    p95_ms: float
    peak_bytes: int
    confirmation_passed: bool
    shadow_passed: bool
    training_count: int
    repaired_cases: int
    training_losses: int
    held_out_losses: int


@dataclass(frozen=True)
class ScopedEvidence(Evidence):
    """The evaluator measured this exact version and its base fallback together."""
    contracts: ContractScope


def _verify_contract_model(path, contracts):
    # Bind the checkpoint field to the same adapter digest the native loader
    # will verify. Keep hashing outside the scheduler lock and bound scratch.
    with path.open("rb") as f:
        size = os.fstat(f.fileno()).st_size
        if not 152 <= size <= 256 << 20:
            raise EvidenceRejected("invalid scoped adapter extent")
        header = f.read(120)
        if header[24:56].hex() != contracts.model:
            raise EvidenceRejected("different scoped checkpoint")
        digest = hashlib.sha256(header)
        left = size - 152
        while left:
            part = f.read(min(left, 1 << 20))
            if not part:
                raise EvidenceRejected("short scoped adapter")
            digest.update(part)
            left -= len(part)
        if digest.hexdigest() != contracts.adapter or f.read(32) != digest.digest():
            raise EvidenceRejected("different scoped adapter")


def finite(value):
    return type(value) in (float, int) and math.isfinite(value)


class EvidenceRejected(PermissionError):
    """The candidate was authorized but independent release checks failed."""


class _FitBusy(RuntimeError):
    """Admission changed between worker selection and fit."""


def _check_sequence_fit(result, targets, replay_targets, *, metal_capture=False, unit_gap=False, projection=None):
    """Require every selected activation mode on both repairs and guards."""
    copies = 3 if metal_capture else 2
    try:
        margin = float(result["min_guard_margin"])
        initial = float(result["initial_nll"])
        final = float(result["training_nll"])
        if projection is None:
            expected_guards = replay_targets
            method = 1 <= int(result["sequence_rank"]) <= 32
        else:
            token, expected_guards = projection
            method = (0 < expected_guards < replay_targets and not metal_capture and not unit_gap
                      and int(result["margin_target"]) == token and "sequence_rank" not in result)
        valid = (targets > 0 and replay_targets > 0 and method
                 and (result.get("unit_gap") == "1" if unit_gap else "unit_gap" not in result)
                 and (result.get("metal_bf16_capture") == "1" if metal_capture
                      else "metal_bf16_capture" not in result)
                 and result["dual_precision"] == result["positive_margin"] == "1"
                 and int(result["targets"]) == copies*targets
                 and int(result["guarded_targets"]) == copies*expected_guards
                 and int(result["protected_targets"]) == copies*replay_targets
                 and float(result["max_protected_logit_drift"]) == 0
                 and math.isfinite(margin) and margin >= .99999
                 and math.isfinite(initial) and 0 <= final < initial)
    except (KeyError, ValueError, TypeError):
        valid = False
    if not valid:
        raise RuntimeError("missing or failed sequence constraints")


class _Worker:
    """One request namespace. All release decisions belong to the controller."""
    def __init__(self, controller, engine, index):
        self.controller, self.engine, self.index = controller, engine, index
        self.frozen_only = controller.frozen_only
        self.requests = {}
        self.counter = self.healthy = self.ticks = 0
        self.last_probe_tick = None
        self.quality_eligible = self.quality_diverted = 0
        self.lock = RLock()
        self.wake = None
        self.failed = False

    def submit(self, *args, **kwargs):
        with self.lock:
            return self.controller._submit_on(self, *args, **kwargs)

    def cancel(self, key):
        with self.lock, self.controller._lock:
            if key not in self.requests:
                return False
            self.requests.pop(key)
            return self.engine.cancel(key)

    def tick(self):
        with self.lock:
            return self.controller._tick_on(self)

    def stats(self):
        with self.controller._lock:
            self.controller._purge()
            return {**self.engine.stats(), **self.controller._status(self)}

    def _suspend_quality_checks(self):
        self.controller._suspend_quality_checks(self)

    def _failed(self):
        self.controller._failed(self)


def _local(version, worker):
    # Base is zero everywhere. Other versions are immutable vectors of handles.
    return version[worker.index] if version else 0


def _format_group(entry):
    """An ordered selection of distinct formats for one authorized record."""
    group = (entry,) if type(entry) is str else entry
    if (type(group) is not tuple or not 1<=len(group)<=4
            or any(type(f) is not str or f not in ("int4","int8","bf16","fp32") for f in group)
            or len(set(group))!=len(group)):
        raise ValueError("expected distinct Metal replay formats")
    return group


def _check_replay_options(size, windows, formats):
    if windows is not None:
        if type(windows) is not tuple or len(windows)!=size:
            raise ValueError("expected one replay window per replay key")
        for pair in windows:
            if (type(pair) is not tuple or len(pair)!=2 or any(type(i) is not int for i in pair)
                    or not 1<=pair[0]<=pair[1]):
                raise ValueError("invalid replay decision range")
    if formats is not None:
        if type(formats) is not tuple or not formats or len(formats)!=size:
            raise ValueError("supply one Metal format selection per replay record")
        for entry in formats:
            _format_group(entry)


def _replay_windows(records, windows):
    """Select inclusive one-based output decisions without altering source records."""
    if windows is None:
        return records
    _check_replay_options(len(records),windows,None)
    selected = []
    for record,(start,end) in zip(records,windows,strict=True):
        if end>len(record.ids)-record.first:
            raise ValueError("replay window exceeds verified continuation")
        selected.append(replace(record,first=record.first+start-1,ids=record.ids[:record.first+end]))
    return selected


def _check_extended_replay(extended,shared):
    if type(extended) is not bool or (extended and shared is not True):
        raise ValueError("extended_replay requires a shared training prefix")


def _metal_replay_counts(replay, formats, *, extended_replay=False):
    if formats is None:
        return {}
    _check_replay_options(len(replay),None,formats)
    counts = {}
    for record,entry in zip(replay,formats,strict=True):
        for fmt in _format_group(entry):
            key = f"metal_{fmt}_rows"
            counts[key] = counts.get(key,0)+len(record.ids)-record.first
    maximum = 512 if extended_replay else 64
    if sum(counts.values())>maximum:
        raise ValueError(f"Metal replay exceeds {maximum} protected decisions")
    return counts


def _check_pacing(pace, targets, replay):
    if type(pace) is not bool or (pace and targets is None and replay is None):
        raise ValueError("pace_metal requires Metal targets or replay and a boolean")


def _check_metal_targets(fmt):
    if fmt is not None and (type(fmt) is not str or fmt not in ("fp32","bf16","int8","int4")):
        raise ValueError("invalid Metal target format")


def _down_payload(repairs, replay, *, compact=False, share_prefix=False, metal_replay=None,
                  extended_replay=False, metal_targets=None, target_windows=None, replay_windows=None):
    """Translate verified teacher-forced positions into bounded CLI prefixes."""
    _check_extended_replay(extended_replay,share_prefix)
    _check_metal_targets(metal_targets)
    if target_windows is not None and metal_targets is None:
        raise ValueError("target_windows requires metal_targets")
    replay_prompts = [r.first for r in replay]
    replay = _replay_windows(replay,replay_windows)
    prompts = [r.first for r in repairs]
    repairs = _replay_windows(repairs,target_windows)
    replay_limit = 1024 if extended_replay else 128
    byte_limit = (2 if extended_replay else 1) << 20
    if (not 1 <= sum(len(r.ids)-r.first for r in repairs) <= 64
            or not 1 <= sum(len(r.ids)-r.first for r in replay) <= replay_limit):
        raise ValueError(f"final FFN requires 1..64 targets and 1..{replay_limit} replay positions")
    payload = bytearray()
    total = 0
    _metal_replay_counts(replay,metal_replay,extended_replay=extended_replay)
    for i,record in enumerate((*replay, *repairs)):
        ids = record.ids
        if record.replay_only:
            tags = ("keep",) if metal_replay is None else tuple(
                "keep-"+fmt for fmt in _format_group(metal_replay[i]))
            if metal_targets and metal_replay and replay_prompts[i]!=record.first:
                tags = tuple(f"keep-at-{fmt} {replay_prompts[i]}" for fmt in _format_group(metal_replay[i]))
            rows = [(tag,record.first,len(ids)-1) for tag in tags]
        elif metal_targets is not None:
            rows = [(f"span-at {prompts[i-len(replay)]}",record.first,len(ids))]
        elif compact and len(ids)-record.first>1:
            rows = [("span", record.first, len(ids))]
        else:
            rows = [("fit", ids[i], i) for i in range(record.first, len(ids))]
        for op, arg, end in rows:
            total += end
            if total > 32768 and not share_prefix:
                raise ValueError("final FFN position budget exceeded")
            line = " ".join(map(str, (op, arg, *ids[:end]))).encode()
            if len(line)>65536 or len(payload)+len(line)+1>byte_limit:
                raise ValueError("final FFN byte budget exceeded")
            payload.extend(line+b"\n")
    if share_prefix and total>32768:
        common,_ = _shared_work(payload)
        if total-common*(payload.count(b"\n")-1)>32768:
            raise ValueError("final FFN shared position budget exceeded")
    return payload


def _check_reuse(reuse,shared,formats):
    if type(reuse) is not bool or (reuse and (not shared or formats is None)):
        raise ValueError("reuse_replay requires share_prefix and metal_replay")


def _shared_work(payload,*,batch_suffixes=False,reuse_replay=False):
    """Expected activation work for validated final FFN rows from _down_payload."""
    prefixes = []
    lengths = []
    seen = set()
    reused = 0
    for line in payload.splitlines():
        kind,arg,*tokens = line.split()
        if kind==b"span-at":
            # The prompt boundary limits sharing. All targets run on Metal.
            prefixes.append(tokens[1:int(arg)])
            continue
        if kind==b"span":
            tokens.pop()  # final label has no input activation
        first = len(tokens) if kind==b"fit" else int(arg)
        if kind.startswith(b"keep-at-"):
            # A different prompt boundary can limit sharing even for a reused CPU row.
            first = int(tokens.pop(0))
            prefixes.append(tokens[:int(arg)-1])
        else:
            prefixes.append(tokens[:first-1])
        if reuse_replay and kind.startswith(b"keep-"):
            key = first,tuple(map(bytes,tokens))
            if key in seen:
                reused += len(tokens)-first+1
                continue
            seen.add(key)
        lengths.append(len(tokens))
    common = len(os.path.commonprefix(prefixes))
    if len(prefixes)<2 or not common:
        raise ValueError("no reusable training prefix")
    work = common,common+sum(n-common for n in lengths)
    if reuse_replay:
        work += (reused,)
    if not batch_suffixes:
        return work
    calls = width = used = peak = 0
    for length in lengths:
        suffix = length-common
        if width and (width==8 or used+suffix>64):
            calls += 1
            width = used = 0
        width += 1
        peak = max(width,peak)
        full,tail = divmod(suffix-1,64)
        calls += full
        used += tail+1
    return (*work,calls+1,peak)


def _check_training_threads(count):
    if type(count) is not int or not 1 <= count <= 128:
        raise ValueError("training_threads must be an integer between 1 and 128")


def _check_down_fit(report, targets, replay, *, center_triples=False, match_triples=None, metal_counts=None):
    counts = metal_counts or {}
    observed = {k:int(v) for k,v in report.items() if k.startswith("metal_")}
    if observed!=counts or (counts and sum(counts.values())!=replay):
        raise RuntimeError("incorrect Metal replay counts")
    replay += sum(counts.values())
    if match_triples is not None:
        norm = float(report.get("update_norm","nan"))
        start = float(report.get("initial_objective","nan"))
        end = float(report.get("objective","nan"))
        if match_triples=="fixed" and (start!=float(report.get("initial_nll","nan"))
                                       or end!=float(report.get("training_nll","nan"))):
            raise RuntimeError("unexpected penalty in fixed-norm fit")
        if ((match_triples!="fixed" and targets%3) or report.get("matched_mode")!=match_triples or not abs(norm-0.1)<=1e-7
                or not float(report.get("training_nll","nan"))<=end<start<math.inf
                or not float(report.get("initial_nll","nan"))<=start):
            raise RuntimeError("failed matched objective checks")
    if center_triples and (targets%3 or int(report.get("centered_triples",0))!=targets//3
            or not float(report.get("training_nll","nan")) <= float(report.get("objective","nan")) < float(report.get("initial_nll","nan"))):
        raise RuntimeError("failed centered triple checks")
    if (int(report.get("targets", 0)) != targets or int(report.get("protected_rows", 0)) != replay
            or not 0 <= float(report.get("max_drift", "nan")) < 1e-4
            or not 0 <= float(report.get("training_nll", "nan")) < float(report.get("initial_nll", "nan")) < math.inf
            or not 1 <= int(report.get("steps", 0)) <= 24
            or int(report.get("rank", 0)) not in range(4, 33, 4)):
        raise RuntimeError("missing or failed final FFN checks")


class Deployment:
    """One release policy for an engine and its replicas in one trust scope."""
    def __init__(self, engine, scope, *, shared=False, mode="off", max_p95_ms=2000,
                 max_peak_bytes=4 << 30, canary_every=10, min_canaries=10,
                 training_deadline=300, max_records=128, max_requests_at_fit=0,
                 quality_probes=(), quality_every=100, replicas=(),
                 quality_spacing_ticks=0, quality_timeout_ms=None, quality_interval_ms=None,
                 quality_admission_limit=None, quality_batch_size=1, quality_prefill_limit=None,
                 quality_decode_interval=0, constant_schema=None):
        probes = tuple(quality_probes)
        if type(quality_batch_size) is not int or not 1<=quality_batch_size<=64:
            raise ValueError("quality batch size must be an integer from 1 to 64")
        if quality_prefill_limit is not None and (
                type(quality_prefill_limit) is not int or not 1<=quality_prefill_limit<=64):
            raise ValueError("quality prefill limit must be an integer from 1 to 64")
        if (type(quality_decode_interval) is not int or quality_decode_interval<0
                or (quality_decode_interval and quality_timeout_ms is None)):
            raise ValueError("decode pacing requires a nonnegative tick interval and a suite timeout")
        self._quality_decode_interval = quality_decode_interval
        self._quality_prefill_limit = quality_prefill_limit
        self._quality_batch_size = quality_batch_size
        if (type(quality_spacing_ticks) is not int or quality_spacing_ticks<0
                or (quality_timeout_ms is not None and
                    (type(quality_timeout_ms) is not int or quality_timeout_ms<1))
                or (quality_spacing_ticks and quality_timeout_ms is None)):
            raise ValueError("spaced probes require a positive integer suite timeout")
        if quality_admission_limit is not None and (
                type(quality_admission_limit) is not int or quality_admission_limit<1
                or not probes or quality_timeout_ms is None):
            raise ValueError("an admission limit requires probes, a positive limit and a suite timeout")
        if quality_interval_ms is not None and (
                type(quality_interval_ms) is not int or not 1 <= quality_interval_ms <= 2**63-1
                or not probes or quality_timeout_ms is None):
            raise ValueError("timed checks require a positive interval, probes and a suite timeout")
        if (type(quality_every) is not int or quality_every < 1 or len(probes) > 64
                or any(type(probe) is not QualityProbe for probe in probes)
                or len({p.prompt for p in probes}) != len(probes)):
            raise ValueError("invalid quality monitoring settings")
        if (type(max_requests_at_fit) is not int or max_requests_at_fit < 0
                or not isinstance(scope, str) or not scope or type(shared) is not bool or mode not in MODES
                or not finite(max_p95_ms) or max_p95_ms <= 0 or not finite(training_deadline)
                or training_deadline <= 0 or type(canary_every) is not int or canary_every < 2
                or any(type(v) is not int or v < 1 for v in (max_peak_bytes, min_canaries, max_records))):
            raise ValueError("invalid deployment settings")
        from .checkpoints import CheckpointPair
        engines = (engine, *replicas)
        self.frozen_only = any(getattr(e, "frozen_only", False) is True for e in engines)
        if self.frozen_only and mode != "off":
            raise ValueError("model supports frozen inference only")
        if any(isinstance(e, CheckpointPair) and e.shared_serving for e in engines):
            raise ValueError("shared checkpoint pairs are serving-only")
        if (len({id(e) for e in engines}) != len(engines) or
                any(not engine.shares_model(e) for e in engines[1:])):
            raise ValueError("expected distinct replicas of the same model")
        self.workers = tuple(_Worker(self,e,i) for i,e in enumerate(engines))
        self._fact_grants = set()
        self._constants = _Constants({} if constant_schema is None else constant_schema)
        self._scope = scope
        self._shared = shared
        self._lock = RLock()
        self._mode, self._paused, self._revision = mode, False, 0
        self._max_p95 = max_p95_ms
        self._max_bytes = max_peak_bytes
        self._every, self._minimum = canary_every, min_canaries
        self._deadline, self._max_records = training_deadline, max_records
        self._max_requests_at_fit = max_requests_at_fit
        self._records = {}
        self._pending = {}
        self._active_path = self._fallback_path = None
        self._issued = {}
        self._contracts = {}
        self._training = self._staging = False
        self._active = (0, BASE)
        self._fallback = (0, BASE)
        self._trial = None
        self._probes, self._quality_every = probes, quality_every
        self._quality_due_ns = None
        self._quality_limit = quality_admission_limit
        self._quality_budget_used = self._quality_diverted = self._quality_eligible = 0
        self._quality_interval_ns = None if quality_interval_ms is None else quality_interval_ms*1_000_000
        self._quality_spacing = quality_spacing_ticks
        self._quality_timeout_ns = None if quality_timeout_ms is None else quality_timeout_ms*1_000_000
        self._checks = {}
        self._live_completed = self._quality_passed = self._quality_failed = 0
        self._rollbacks = 0
        self._audit = deque(maxlen=1024)
        self._fits = deque(maxlen=32)
        self._last_rollback = None
        self._log("start")

    def _log(self, action):
        self._audit.append((time.time(), self._revision, self._mode, action, self._active[1]))

    def audit(self):
        with self._lock:
            return tuple(self._audit)

    def configure(self, mode, *, paused=False):
        if self.frozen_only and mode != "off":
            raise ValueError("model supports frozen inference only")
        if mode not in MODES or type(paused) is not bool:
            raise ValueError("invalid mode or pause setting")
        with self._lock:
            if (mode, paused) == (self._mode, self._paused):
                return
            if mode in ("off", "observe", "manual") and self._mode in ("auto", "assisted"):
                self._pending.clear()
            self._mode, self._paused = mode, paused
            self._invalidate("configure")
            self._purge()

    def _invalidate(self, action):
        self._revision += 1
        self._issued.clear()
        if self._trial:
            self._discard_check(self._trial[0])
            self._retire(self._trial[0])
            self._trial = None
        self._log(action)

    def _renew_quality_window(self):
        self._quality_budget_used = 0
        # Count from promotion or the last replica's successful completion.
        if self._quality_interval_ns is not None:
            self._quality_due_ns = time.monotonic_ns()+self._quality_interval_ns
            for worker in self.workers:
                if not worker.failed and worker.wake:
                    worker.wake()

    def _purge(self):
        if self._quality_due_ns is not None and time.monotonic_ns() >= self._quality_due_ns:
            self._start_checks(self._active[0],periodic=True)
            self._live_completed = 0
        if self._quality_timeout_ns is not None and self._checks:
            now_ns = time.monotonic_ns()
            # Several replicas may be overdue for the same version. Rolling
            # back one version can also invalidate another staged candidate.
            for key,check in tuple(self._checks.items()):
                if (self._checks.get(key) is check and check.deadline_ns is not None
                        and now_ns>=check.deadline_ns):
                    self._quality_failed += 1
                    self._rollback(key[0],"quality-timeout")
        now = time.time()
        if self._constants.live:
            self._constants.purge(now)
        for grant in tuple(self._fact_grants):
            if (self._constants.live.get(grant.revision.name) is not grant.revision
                    or self._mode != "auto"):
                self._fact_grants.remove(grant)
        for key in list(self._records):
            grant = self._records[key].fact_grant
            if self._records[key].expires <= now or (grant is not None and grant not in self._fact_grants):
                self._records.pop(key)
                self._pending.pop(key, None)
        for digest, issued in list(self._issued.items()):
            if any(k not in self._records for k in issued.sources):
                self._issued.pop(digest)
        if self._trial:
            _, candidate, evidence = self._trial
            if evidence.expires <= now or any(k not in self._records for k in candidate.sources):
                self._invalidate("expired")

    def _constant_scope(self, scope):
        if type(scope) is not str or scope != self._scope:
            raise PermissionError("constant outside deployment scope")

    def update_constant(self, name, expected, evidence, *, scope, approved=False,
                        shared_consent=False):
        return self.update_constants(((name, expected, evidence),), scope=scope,
                                     approved=approved, shared_consent=shared_consent)[0]

    def update_constants(self, changes, *, scope, approved=False, shared_consent=False):
        """Commit a tuple of (name, expected revision, evidence) changes together."""
        with self._lock:
            self._constant_scope(scope)
            if (self._mode in ("off", "observe") or self._paused or approved is not True
                    or (self._shared and shared_consent is not True)):
                raise PermissionError("constant update not authorized")
            revisions = self._constants.update_many(changes, time.time())
            if self._fact_grants:
                self._purge()
            self._log("constant-update")
            return revisions

    def revoke_constant(self, name, expected, *, scope):
        with self._lock:
            self._constant_scope(scope)
            number = self._constants.revoke(name, expected, time.time())
            if self._fact_grants:
                self._purge()
            self._log("constant-revoke")
            return number

    def submit_with_constant(self, name, prompt, max_tokens=16, *, scope, replica=0, base_only=False):
        key, revisions = self.submit_with_constants((name,), prompt, max_tokens, scope=scope,
                                                    replica=replica, base_only=base_only)
        return key, revisions[0]

    def submit_with_constants(self, names, prompt, max_tokens=16, *, scope, replica=0, base_only=False):
        """Bind all requested revisions in tuple order and select the adapter under one lock."""
        if type(base_only) is not bool:
            raise ValueError("base_only must be boolean")
        if type(replica) is not int or not 0 <= replica < len(self.workers):
            raise ValueError("invalid replica")
        worker = self.workers[replica]
        with worker.lock, self._lock:
            self._constant_scope(scope)
            if self._mode in ("off", "observe") or self._paused:
                raise PermissionError("constant retrieval disabled")
            if type(prompt) is not str or not prompt:
                raise ValueError("expected a nonempty coding prompt")
            revisions = self._constants.read_many(names, time.time())
            text = "".join(f"{rev.name} = {rev.value}\n" for rev in revisions) + prompt
            return self._admit(worker, base_only, text, max_tokens), revisions

    def collect_bit_skill(self, skill, cli, *, scope, expires, consent=False,
                          shared_consent=False, snapshots=False):
        """Run a fixed frozen-checkpoint lesson on a trusted local operator thread."""
        from .intake import BitSkill, _probe
        if type(snapshots) is not bool:
            raise ValueError("expected a boolean lesson selector")
        if type(skill) is not BitSkill:
            raise ValueError("expected a built-in bit skill")
        return self._collect_probe(scope, expires, consent, shared_consent,
                                   lambda model, check: _probe(skill, cli, model, check, snapshots=snapshots))

    def collect_claim(self, proposal, cli, *, scope, expires, consent=False, shared_consent=False):
        """Accept only independently proved, canonical lessons with a reproduced model error."""
        from .proof_intake import motion_lesson, probe_motion
        lesson = motion_lesson(proposal)
        if lesson is None:
            return None
        return self._collect_probe(scope, expires, consent, shared_consent,
                                   lambda model, check: probe_motion(lesson, cli, model, check))

    def _collect_probe(self, scope, expires, consent, shared_consent, probe):
        with self._lock:
            revision = self._revision

        engine = self.workers[0].engine

        def check():
            with self._lock:
                if (type(scope) is not str or scope != self._scope or self._mode == "off"
                        or self._paused or revision != self._revision or self._active[1] != BASE
                        or consent is not True or (self._shared and shared_consent is not True)
                        or not finite(expires) or expires <= time.time()):
                    raise PermissionError("synthetic probe not authorized")

            if (not engine._handle or engine._checkpoint_stamp is None
                    or _checkpoint_stamp(engine._checkpoint_path) != engine._checkpoint_stamp):
                raise PermissionError("checkpoint unavailable or changed")

        check()
        result = probe(engine._checkpoint_path, check)
        if result is None:
            return None
        first, ids = result
        check()
        commit = self._prepare_collection(Repair(
            scope, expires, first, ids, consent=True, redacted=True,
            reproduced=True, verified=True, shared_consent=shared_consent is True))
        with self._lock:
            check()
            return commit()

    def _validate_repair(self, repair):
        """Check evidence before host review and again at collection under the lock."""
        if (self._mode == "off" or type(repair) is not Repair or repair.scope != self._scope
                or type(repair.replay_only) is not bool or not finite(repair.expires) or repair.expires <= time.time()
                or not all(x is True for x in (repair.consent, repair.redacted, repair.reproduced,
                                               repair.verified))
                or (self._shared and repair.shared_consent is not True)):
            raise PermissionError("repair not authorized")
        if (type(repair.ids) is not tuple or type(repair.first) is not int
                or not 0 < repair.first < len(repair.ids) <= 32768
                or any(type(i) is not int or not 0 <= i < 2**32 for i in repair.ids)):
            raise ValueError("invalid repair tokens")

        grant = repair.fact_grant
        if grant is not None and (grant not in self._fact_grants
                or self._constants.live.get(grant.revision.name) is not grant.revision
                or repair.expires > grant.task.expires
                or (repair.first, *repair.ids) != grant.task.canonical):
            raise PermissionError("invalid fact grant")

    def collect(self, repair):
        """Screen trusted token IDs before either replay or training admission."""
        commit = self._prepare_collection(repair)
        return commit()

    def _prepare_collection(self, repair, *, verified_parent=None):
        """Keep decoding outside the serving lock. Bind the commit to this exact lesson."""
        from .checkpoints import CheckpointPair

        with self._lock:
            self._purge()
            self._validate_repair(repair)
            revision = self._revision
            source = self.workers[0].engine
            pair = source if isinstance(source, CheckpointPair) else None
            if pair is not None:
                with pair._lock:
                    pair._check()
                    if verified_parent is not None and verified_parent != pair._live.digest:
                        raise PermissionError("verification belongs to another checkpoint")
                    if repair.fact_grant is not None and (
                            pair._live.failed or repair.fact_grant.parent != pair._live.digest):
                        raise PermissionError("inactive fact checkpoint")
                    if repair.checkpoint_parent is not None and repair.checkpoint_parent != pair._live.digest:
                        raise PermissionError("repair belongs to another checkpoint")
                    engine = pair._live.engine
                    switches = (pair._switches, pair._rollbacks)
            else:
                if repair.checkpoint_parent is not None or verified_parent is not None:
                    raise PermissionError("checkpoint repair requires a checkpoint pair")
                engine = source

        ids, first = repair.ids, repair.first
        screen_repair(engine, ids, first)
        key = hashlib.sha256(" ".join(map(str, ids)).encode()).hexdigest()

        def commit():
            with self._lock:
                self._purge()
                self._validate_repair(repair)
                if (revision != self._revision or self.workers[0].engine is not source
                        or repair.ids is not ids or repair.first != first):
                    raise PermissionError("stale repair screening")
                with pair._lock if pair is not None else nullcontext():
                    if pair is not None:
                        pair._check()
                        if (pair._live.engine is not engine or pair._live.failed
                                or switches != (pair._switches, pair._rollbacks)):
                            raise PermissionError("stale repair screening")
                    old = self._records.get(key)
                    if old is not None and verified_parent is not None and old.checkpoint_parent != verified_parent:
                        # Only a fresh verification on the current parent may take
                        # the same slot. Never demote a mandatory replay to a repair.
                        if (repair.checkpoint_parent is not None or old.ids != ids or old.first != first
                                or (old.replay_only and not repair.replay_only)
                                or self._training or self._staging or self._trial or self._issued):
                            raise PermissionError("incompatible checkpoint renewal")
                        if old.fact_grant is not None:
                            grant = repair.fact_grant
                            if (grant is None or grant.revision is not old.fact_grant.revision
                                    or grant.task.prompt != old.fact_grant.task.prompt):
                                raise PermissionError("missing renewed fact authority")
                    elif old is not None or len(self._records) >= self._max_records:
                        raise ValueError("duplicate repair or record limit")
                    self._records[key] = (replace(repair, checkpoint_parent=pair._live.digest)
                                          if pair is not None else repair)
                    if old is not None and repair.replay_only:
                        self._pending.pop(key, None)
                    if not repair.replay_only and self._mode in ("assisted", "auto"):
                        self._pending[key] = None
                    self._log("collect-replay" if repair.replay_only else "collect")
                    return key

        return commit

    def forget(self, key):
        with self._lock:
            if self._records.pop(key, None) is not None:
                self._pending.pop(key, None)
                self._invalidate("forget")

    def _authorized(self, revision, keys):
        self._purge()
        if (revision != self._revision or self._paused or self._mode not in ("manual", "assisted", "auto")
                or not keys or any(k not in self._records for k in keys)):
            raise PermissionError("training or promotion permission expired")

    def _fit_busy(self):
        return (self._training or self._staging or self._trial is not None
                or any(w.failed for w in self.workers) or bool(self._checks)
                or sum(len(w.requests) for w in self.workers) > self._max_requests_at_fit)

    def fit(self, executable, model, output, keys, *, epochs=20, requested=False, parent=None,
            replay_keys=(), _revision=None):
        """One worker per deployment. Run on an operator thread outside the event loop."""
        return self._fit(executable, model, output, keys, epochs=epochs, requested=requested,
                         parent=parent, replay_keys=replay_keys, _revision=_revision, sequence=False)

    def fit_sequence(self, executable, model, output, keys, *, replay_keys, requested=False,
                     metal_capture=False, unit_gap=False, _revision=None, _projection=None, _selection=None):
        """Fit a fresh head from CPU captures and optional Metal BF16 KV observations."""
        if type(unit_gap) is not bool:
            raise ValueError("unit_gap must be a boolean")
        if type(metal_capture) is not bool:
            raise ValueError("metal_capture must be a boolean")
        return self._fit(executable, model, output, keys, epochs=None, requested=requested,
                         parent=None, replay_keys=replay_keys, _revision=_revision, sequence=True,
                         metal_capture=metal_capture, unit_gap=unit_gap, projection=_projection, selection=_selection)

    def fit_final_down(self, executable, model, output, keys, *, replay_keys, requested=False,
                       parent=None, seed=42, compact=False, center_triples=False, match_triples=None, fixed_norm=False, training_threads=1, share_prefix=False, batch_suffixes=False, metal_replay=None, replay_windows=None, extended_replay=False, reuse_replay=False, metal_targets=None, target_windows=None, pace_metal=False, _revision=None):
        """Fit a final-block correction. Optional metal_replay is a tuple of KV
        format selections in replay_keys order. Each entry is a format name or
        a tuple of distinct formats for that record. Each tag adds both CPU and
        Metal replay work. Authorization and expiration remain per source key.
        replay_windows optionally supplies one (start, end) tuple per replay
        key, inclusive and one-based within the verified continuation.
        extended_replay opts into 1024 combined positions with share_prefix.
        reuse_replay skips duplicate CPU captures on shared tagged replay.
        Every logical row still counts toward the original limits.
        metal_targets selects one Metal KV format for target capture. Repair.first
        marks the prompt length. pace_metal pauses the trainer between GPU commands. Optional target_windows select inclusive one-based
        continuation decisions per repair without changing the source records.
        """
        _check_training_threads(training_threads)
        _check_metal_targets(metal_targets)
        _check_pacing(pace_metal,metal_targets,metal_replay)
        if metal_targets is not None and (center_triples or match_triples is not None):
            raise ValueError("Metal spans are incompatible with triple objectives")
        if match_triples is not None and (match_triples not in ("plain","assignment","margin")
                                          or center_triples or parent is not None):
            raise ValueError("invalid matched training configuration")
        if type(fixed_norm) is not bool or (fixed_norm and (center_triples or parent is not None or match_triples is not None)):
            raise ValueError("fixed_norm requires a frozen base and no triple objective")
        if type(center_triples) is not bool or (center_triples and parent is not None):
            raise ValueError("center_triples requires a boolean and a frozen base")
        if type(share_prefix) is not bool:
            raise ValueError("share_prefix must be a boolean")
        if type(batch_suffixes) is not bool or (batch_suffixes and not share_prefix):
            raise ValueError("batch_suffixes requires a shared training prefix")
        _check_extended_replay(extended_replay,share_prefix)
        _check_reuse(reuse_replay,share_prefix,metal_replay)
        if type(compact) is not bool:
            raise ValueError("compact must be a boolean")
        if type(seed) is not int or not 0 <= seed < 2**32:
            raise ValueError("invalid final FFN seed")
        return self._fit(executable, model, output, keys, epochs=None, requested=requested,
                         parent=parent, replay_keys=replay_keys, _revision=_revision,
                         sequence=False, down_seed=seed, compact=compact, center_triples=center_triples,
                         match_triples="fixed" if fixed_norm else match_triples, training_threads=training_threads,
                         share_prefix=share_prefix,batch_suffixes=batch_suffixes,metal_replay=metal_replay,
                         replay_windows=replay_windows,extended_replay=extended_replay,reuse_replay=reuse_replay,
                         metal_targets=metal_targets,target_windows=target_windows,pace_metal=pace_metal)

    def _fit(self, executable, model, output, keys, *, epochs, requested, parent, replay_keys,
             _revision, sequence, metal_capture=False, unit_gap=False, projection=None, selection=None, down_seed=None, compact=False, center_triples=False, match_triples=None, training_threads=1, share_prefix=False, batch_suffixes=False, metal_replay=None, replay_windows=None, extended_replay=False, reuse_replay=False, metal_targets=None, target_windows=None, pace_metal=False):
        down = down_seed is not None
        repairs, replay = tuple(keys), tuple(replay_keys)
        keys = repairs + replay
        with self._lock:
            if _revision is not None and (_revision != self._revision or any(k not in self._pending for k in repairs)):
                raise PermissionError("worker authorization changed")
            revision = self._revision
            self._authorized(revision, keys)
            if any(self._records[k].fact_grant is not None for k in keys):
                raise PermissionError("fact learning requires the bound checkpoint worker")
            if (not repairs or any(self._records[k].replay_only for k in repairs)
                    or any(not self._records[k].replay_only for k in replay)):
                raise PermissionError("invalid repair or replay role")
            if self._mode == "manual" and requested is not True:
                raise PermissionError("operator training request required")
            if self._fit_busy():
                raise _FitBusy("defer training while busy")
            if sequence and (not replay or self._active[1] != BASE):
                raise ValueError("sequence fitting requires replay and the frozen base")
            if len(set(keys)) != len(keys) or (not sequence and not down and (type(epochs) is not int or not 1 <= epochs <= 100)):
                raise ValueError("invalid training job")
            expected = self._active[1]
            if (parent is None) != (expected == BASE):
                raise ValueError("expected current parent")
            if down:
                if center_triples or match_triples not in (None,"fixed"):
                    records = [self._records[k] for k in repairs]
                    if (len(records)%3 or any(len(r.ids)-r.first!=1 for r in records)
                            or any(len({r.ids[-1] for r in records[i:i+3]})!=3 for i in range(0,len(records),3))):
                        raise ValueError("expected distinct single-token targets in triples")
                sources = [self._records[k] for k in replay]
                guards = _replay_windows(sources,replay_windows)
                metal_counts = _metal_replay_counts(guards,metal_replay,extended_replay=extended_replay)
                payload = _down_payload([self._records[k] for k in repairs],sources,compact=compact,replay_windows=replay_windows,
                                        share_prefix=share_prefix,metal_replay=metal_replay,
                                        extended_replay=extended_replay,metal_targets=metal_targets,
                                        target_windows=target_windows)
                if share_prefix:
                    work = _shared_work(payload,batch_suffixes=batch_suffixes,reuse_replay=reuse_replay)
            else:
                payload = bytearray()
                for key in keys:
                    r = self._records[key]
                    payload.extend((" ".join(map(str, (r.first, *r.ids))) + "\n").encode())
                    if len(payload) > 1 << 20:
                        raise ValueError("training job exceeds input budget")
            repair_targets = sum(len(self._records[k].ids)-self._records[k].first for k in repairs)
            if down:
                if target_windows is not None:
                    repair_targets = sum(end-start+1 for start,end in target_windows)
                # Count logical guards even when CPU captures are reused.
                replay_targets = sum(metal_counts.values()) if metal_counts else sum(
                    len(g.ids)-g.first for g in guards)
            else:
                replay_targets = sum(len(self._records[k].ids)-self._records[k].first for k in replay)
            self._training = True
            self._fit_started = time.monotonic()
            self._log("fit-start")
        try:
            output = Path(output)
            with tempfile.TemporaryDirectory(dir=output.parent) as tmp:
                path = Path(tmp) / "candidate.slie"
                command = [executable, model, path]
                if down:
                    command.extend(["--seed", str(down_seed)])
                    if pace_metal:
                        command.append("--pace-metal")
                    if metal_targets is not None:
                        command.extend(["--metal-targets",metal_targets])
                    if extended_replay:
                        command.append("--extended-replay")
                    if reuse_replay:
                        command.append("--reuse-replay")
                    if metal_counts:
                        command.append("--metal-replay")
                    if share_prefix:
                        command.append("--share-prefix")
                        if batch_suffixes:
                            command.append("--batch-suffixes")
                    if center_triples:
                        command.append("--center-triples")
                    if match_triples=="fixed":
                        command.append("--fixed-norm")
                    elif match_triples is not None:
                        command.extend(["--match-triples",match_triples])
                    if parent is not None:
                        command.extend(["--parent", parent])
                elif sequence:
                    if selection is not None:
                        command.append("--debug-select")
                    if projection is None:
                        command.extend(["--sequence-margin", "--recompute-logits"])
                    else:
                        command.extend(["--positive-margin", "--guard-replay"])
                    command.extend(["--dual-precision", "--protect-last", str(len(replay))])
                    if unit_gap:
                        command.append("--unit-gap")
                    if metal_capture:
                        command.append("--metal-bf16-capture")
                else:
                    command.extend(["--epochs", str(epochs)])
                    if replay:
                        command.extend(["--distill-last", str(len(replay))])
                    if parent is not None:
                        command.extend(["--parent", parent])
                with self._lock:
                    self._authorized(revision, keys)
                    worker = subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                              stderr=subprocess.DEVNULL, env={**os.environ, "SLIE_THREADS": str(training_threads)})
                # A timed-out communicate() may still have unwritten input.
                # Retrying without input can leave the child waiting for EOF.
                # Keep a single pipe pump while polling authorization separately.
                with worker, ThreadPoolExecutor(max_workers=1) as io:
                    deadline = time.monotonic() + self._deadline
                    try:
                        transfer = io.submit(worker.communicate,payload)
                        while not transfer.done():
                            remaining = deadline-time.monotonic()
                            if remaining<=0:
                                raise TimeoutError("training deadline exceeded")
                            wait([transfer],timeout=min(.1,remaining))
                            with self._lock:
                                self._authorized(revision, keys)
                        stdout, _ = transfer.result()
                    finally:
                        if worker.poll() is None:
                            worker.kill()
                            worker.wait()
                if worker.returncode or time.monotonic() > deadline:
                    raise RuntimeError("training failed or timed out")
                result = dict(line.split("\t") for line in stdout.decode().splitlines())
                if down:
                    _check_down_fit(result, repair_targets, replay_targets, center_triples=center_triples,
                                    match_triples=match_triples,metal_counts=metal_counts)
                    if result.get("target_kv")!=metal_targets:
                        raise RuntimeError("incorrect Metal target format")
                    if metal_counts or extended_replay or metal_targets is not None:
                        header = f"final-down-v1/log2/seed{down_seed}\n"
                        if center_triples:
                            header += "center-triples-v1\n"
                        if match_triples:
                            header += f"matched-{match_triples}-v1\n"
                        if share_prefix:
                            header += "shared-prefix-v1\n"
                        if batch_suffixes:
                            header += "batch-suffixes-v1\n"
                        if metal_counts:
                            header += "metal-tagged-replay-v1\n"
                        if extended_replay:
                            header += "extended-replay-v1\n"
                        if reuse_replay:
                            header += "reuse-replay-v1\n"
                        if metal_targets is not None:
                            header += f"metal-targets-v1/{metal_targets}\n"
                        recipe = hashlib.sha256(header.encode()+payload).digest()
                        with path.open("rb") as artifact:
                            prefix = artifact.read(88)
                        if (prefix[:8]!=b"SLIEFFN1" or prefix[56:88]!=recipe
                                or result.get("recipe_id")!=recipe.hex()):
                            raise RuntimeError("incorrect extended replay recipe" if extended_replay else "incorrect Metal replay recipe")
                    if share_prefix:
                        fields = ("shared_prefix","processed_tokens")
                        if reuse_replay:
                            fields += ("reused_cpu_rows",)
                            if "reused_cpu_rows" not in result:
                                raise RuntimeError("missing CPU reuse count")
                        if batch_suffixes:
                            fields += ("suffix_batches","peak_forks")
                        if tuple(int(result.get(k,0)) for k in fields)!=work:
                            raise RuntimeError("incorrect shared training work")
                elif sequence:
                    _check_sequence_fit(result, repair_targets, replay_targets,
                                        metal_capture=metal_capture, unit_gap=unit_gap, projection=projection)
                elif replay and (int(result.get("distilled_targets",0))!=replay_targets
                               or result.get("replay_top1_changes")!="0"
                               or not 0<=float(result.get("mean_replay_kl","nan"))<=.02):
                    raise RuntimeError("missing or failed replay constraints")
                if selection is not None:
                    from .weight_audit import selected_weights
                    layout, targets = selection
                    mask = selected_weights(path, result["adapter_id"], layout, targets, int(result["selected_weights"]))
                    if len(mask) != int(result["sequence_rank"]):
                        raise RuntimeError("debugger rank mismatch")
                if result["parent_id"] != expected:
                    raise ValueError("trained against a different parent")
                candidate = Candidate(output, result["adapter_id"], expected, self._scope, revision, keys, final_down=down)
                with self._lock:
                    self._authorized(revision, keys)
                    os.link(path, output)
                    if len(self._issued) >= self._max_records:
                        self._issued.pop(next(iter(self._issued)))
                    self._issued[candidate.digest] = candidate
                    for key in keys:
                        self._pending.pop(key, None)
                    row = dict(at=time.time(), digest=candidate.digest, parent=expected,
                               duration_ms=round(1000*(time.monotonic()-self._fit_started)),
                               targets=repair_targets, replay=replay_targets)
                    for key in ("initial_nll", "training_nll", "mean_replay_kl", "steps", "rank",
                                "protected_targets", "max_protected_logit_drift", "min_guard_margin",
                                "sequence_rank"):
                        try:
                            value = float(result[key])
                        except (KeyError, TypeError, ValueError, OverflowError):
                            continue
                        if math.isfinite(value):
                            row[key] = value
                    if sequence:
                        row["protection"] = "projection" if projection else "sequence"
                        row["guarded_targets"] = int(result["guarded_targets"])
                        if selection is not None:
                            row["protection"] = "debug-select"
                            row["selected_weights"] = int(result["selected_weights"])
                            row["output_weights"] = layout.hidden * layout.vocab
                        if projection:
                            row["sequence_rank"] = 1
                    self._fits.append(row)
                    self._log("fit-finished")
                return candidate
        except Exception:
            with self._lock:
                self._log("fit-failed")
            raise
        finally:
            with self._lock:
                self._training = False

    def monitor_snapshot(self):
        """Read bounded scalar telemetry without expiring records or changing routing."""
        with self._lock:
            return dict(self._status(), mode=self._mode, paused=self._paused, revision=self._revision,
                        training=self._training, staging=self._staging,
                        elapsed=round(time.monotonic()-self._fit_started, 1) if self._training else None,
                        records=len(self._records), pending=len(self._pending),
                        fallback=self._fallback[1], trial=self._trial[1].digest if self._trial else None,
                        minimum=self._minimum, healthy=[w.healthy for w in self.workers],
                        last_rollback=self._last_rollback, fits=[dict(r) for r in reversed(self._fits)],
                        audit=list(reversed(self._audit))[:128])

    def _validate(self, c, e):
        try:
            self._validate_evidence(c, e)
        except EvidenceRejected:
            self._record_evaluation(c, e, False)
            raise
        self._record_evaluation(c, e, True)

    def _record_evaluation(self, c, e, passed):
        if (type(e) not in (Evidence, ScopedEvidence)
                or (e.digest, e.parent, e.scope) != (c.digest, c.parent, c.scope)):
            return
        for row in reversed(self._fits):
            if row["digest"] == c.digest:
                row["passed"] = passed
                for key in ("held_out_count", "net_wins", "nll_gain", "retention_count",
                            "lost_cases", "retention_nll_increase", "p95_ms", "peak_bytes",
                            "training_count", "repaired_cases", "training_losses", "held_out_losses"):
                    value = getattr(e, key)
                    row[key] = value if type(value) in (float, int) and abs(value) < 1e100 else None
                break

    def _validate_evidence(self, c, e):
        if type(c) is not Candidate:
            raise PermissionError("invalid candidate")
        self._authorized(c.revision, c.sources)
        if (self._issued.get(c.digest) != c or c.parent != self._active[1]
                or c.scope != self._scope):
            raise PermissionError("candidate identity mismatch")
        if type(e) is ScopedEvidence:
            table = e.contracts
            if (type(table) is not ContractScope or not table.keys or table.adapter != c.digest
                    or table.scope != c.scope):
                raise EvidenceRejected("contract scope mismatch")
        if (type(e) not in (Evidence, ScopedEvidence) or (e.digest, e.parent, e.scope) != (c.digest, c.parent, c.scope)
                or e.confirmation_passed is not True or e.shadow_passed is not True
                or not all(finite(x) for x in (e.expires, e.nll_gain, e.retention_nll_increase, e.p95_ms))
                or not all(type(x) is int for x in (e.held_out_count, e.net_wins, e.retention_count,
                                                    e.lost_cases, e.peak_bytes, e.training_count,
                                                    e.repaired_cases, e.training_losses, e.held_out_losses))
                or not 1 <= e.repaired_cases <= e.training_count
                or e.training_losses != 0 or e.held_out_losses != 0
                or e.expires <= time.time() or not 1 <= e.net_wins <= e.held_out_count
                or e.nll_gain < 0.01 or e.retention_count <= 0 or e.lost_cases != 0
                or e.retention_nll_increase > 0.02 or not 0 < e.p95_ms <= self._max_p95
                or not 0 < e.peak_bytes <= self._max_bytes):
            raise EvidenceRejected("missing or failed independent checks")

    def _check_release(self, candidate, evidence, approved):
        self._validate(candidate, evidence)
        if any(w.failed for w in self.workers):
            raise RuntimeError("replica unavailable")
        if self._mode != "auto" and approved is not True:
            raise PermissionError("operator approval required")

    def _retire(self, version):
        # A list contains partial handles from staging, never a live version.
        if type(version) is tuple:
            self._contracts.pop(version, None)
        for worker, handle in zip(self.workers, version):
            worker.engine._retire(handle)

    def _start_checks(self, version, *, periodic=False):
        if version == self._active[0]:
            self._quality_due_ns = None
        deadline = None if self._quality_timeout_ns is None else time.monotonic_ns()+self._quality_timeout_ns
        spacing = self._quality_spacing if periodic else 0
        for worker in self.workers:
            if not worker.failed:
                self._checks[version,worker.index] = _Suite(deadline_ns=deadline,spacing=spacing)
                if worker.wake:
                    worker.wake()

    def _checking(self, version):
        return any(v == version for v,_ in self._checks)

    def stage(self, candidate, evidence, *, approved=False):
        with self._lock:
            self._check_release(candidate, evidence, approved)
            if self._trial or self._staging or self._training:
                raise RuntimeError("rollout already in progress")
            self._staging = True
        try:
            if type(evidence) is ScopedEvidence:
                _verify_contract_model(candidate.path, evidence.contracts)
            with self._lock:
                self._check_release(candidate, evidence, approved)
                if self._fallback[0]:
                    self._retire(self._fallback[0])
                    self._fallback = (0, BASE)
                    self._fallback_path = None
            handles = []
            try:
                for worker in self.workers:
                    extra = {"final_down": True} if candidate.final_down else {}
                    handles.append(worker.engine._stage(candidate.path, candidate.digest, candidate.parent, **extra))
            except Exception:
                self._retire(handles)
                with self._lock:
                    self._log("staging-aborted")
                raise
            version = tuple(handles)
            with self._lock:
                try:
                    self._check_release(candidate, evidence, approved)
                except Exception:
                    self._retire(version)
                    raise
                if type(evidence) is ScopedEvidence:
                    self._contracts[version] = evidence.contracts
                self._trial = (version, candidate, evidence)
                for worker in self.workers:
                    worker.counter = worker.healthy = 0
                if self._probes:
                    self._start_checks(version)
                    self._log("quality-start")
                else:
                    self._log("canary")
        finally:
            with self._lock:
                self._staging = False

    def _rollback(self, version, reason):
        if not version:
            return
        if self._trial and self._trial[0] == version:
            withdrawn = self._trial[1].digest
            self._invalidate(reason)
        elif self._active[0] == version:
            withdrawn = self._active[1]
            self._discard_check(version)
            self._retire(version)
            self._live_completed = 0
            self._quality_due_ns = None
            self._active, self._fallback = self._fallback, (0, BASE)
            self._active_path, self._fallback_path = self._fallback_path, None
            # A restored adapter must pass a fresh suite before receiving a
            # new admission allowance. Never reset its exposure on rollback.
            self._quality_budget_used = (self._quality_limit or 0) if self._active[0] else 0
            self._invalidate(reason)
            if self._probes and self._active[0]:
                self._start_checks(self._active[0])
        else:
            return
        self._rollbacks += 1
        self._last_rollback = dict(at=time.time(), reason=reason, withdrawn=withdrawn, restored=self._active[1])

    def incident(self, digest):
        """A trusted monitor reports a quality, latency or memory breach by digest."""
        with self._lock:
            if self._trial and self._trial[1].digest == digest:
                self._rollback(self._trial[0], "canary-incident")
            elif self._active[1] == digest:
                self._rollback(self._active[0], "live-incident")

    def select_base(self):
        with self._lock:
            self._invalidate("select-base")
            self._discard_check(self._active[0])
            self._live_completed = 0
            for version, _ in (self._active, self._fallback):
                if version:
                    self._retire(version)
            self._quality_due_ns = None
            self._quality_budget_used = 0
            self._active = self._fallback = (0, BASE)
            self._active_path = self._fallback_path = None

    def _discard_check(self, version):
        for worker in self.workers:
            check = self._checks.pop((version,worker.index),None)
            if check:
                check.cancel(worker)

    def _failed(self, worker):
        with self._lock:
            if worker.failed:
                return
            worker.failed = True
            if self._trial:
                self._rollback(self._trial[0], "replica-unavailable")
            for version,index in tuple(self._checks):
                if index == worker.index:
                    check = self._checks.pop((version,index))
                    check.cancel(worker)
                    # If this was the last pending replica, every surviving
                    # worker already passed. No later event can renew the timer.
                    if (version == self._active[0] and not self._checking(version)
                            and any(not w.failed for w in self.workers)):
                        self._renew_quality_window()
            self._log("replica-unavailable")

    def _suspend_quality_checks(self, worker=None):
        """Release private queue pins on shutdown. Restart on the next tick."""
        with self._lock:
            for key,check in tuple(self._checks.items()):
                target = self.workers[key[1]]
                if worker is None or worker is target:
                    check.cancel(target)
                    self._checks[key] = _Suite(deadline_ns=check.deadline_ns,spacing=check.spacing)

    def _schedule_checks(self, worker):
        if not self._checks:
            return
        room = None
        if self._quality_prefill_limit is not None:
            # Share one prompt budget across staged and active suites. A
            # matcher initializes remaining on its first event, including
            # empty pieces. Decoding probes do not need another prompt slot.
            waiting = sum(start is not None for _,start in worker.requests.values())
            prefilling = sum(check.remaining is None
                             for (_,i),suite in self._checks.items() if i==worker.index
                             for check in suite.running.values())
            room = max(1,self._quality_prefill_limit-waiting)-prefilling
        # Once a client is streaming, spread new private prompts across
        # dispatches. Never delay decoding or discard already admitted work.
        if self._quality_decode_interval and any(start is None for _,start in worker.requests.values()):
            if (worker.last_probe_tick is not None and
                    worker.ticks-worker.last_probe_tick<self._quality_decode_interval):
                return
            room = 1 if room is None else min(room,1)
        for (version,index),suite in tuple(self._checks.items()):
            if index != worker.index or self._checks.get((version,index)) is not suite:
                continue
            if worker.requests and worker.ticks<suite.resume_tick:
                continue
            # With spacing, finish an entire group before beginning the gap.
            # Otherwise refill free slots as individual probes finish.
            while suite.submitted<len(self._probes) and len(suite.running)<self._quality_batch_size:
                if suite.spacing and suite.running and suite.submitted%self._quality_batch_size==0:
                    break
                if room is not None and room<=0:
                    return
                probe = self._probes[suite.submitted]
                try:
                    key = worker.engine._submit(_local(version,worker), probe.prompt, probe.max_tokens)
                except BusyError:
                    return
                except ValueError:
                    self._quality_failed += 1
                    self._rollback(version, "quality-admission")
                    break
                suite.running[key] = _Check(index=suite.submitted)
                suite.submitted += 1
                if self._quality_decode_interval:
                    worker.last_probe_tick = worker.ticks
                if room is not None:
                    room -= 1

    def _check_event(self, worker, version, event):
        suite = self._checks.get((version,worker.index))
        if not suite or event.id not in suite.running:
            return
        check = suite.running[event.id]
        probe = self._probes[check.index]
        # Validate the entire token before stopping at a line boundary.
        stop = probe.first_line and b"\n" in event.piece
        if not check.accept(probe,event.piece,stop or bool(event.finish)):
            self._quality_failed += 1
            self._rollback(version, "quality-mismatch")
            return
        if stop and not event.finish and not worker.engine.cancel(event.id):
            self._quality_failed += 1
            self._rollback(version, "quality-cancel")
            return
        if event.finish or stop:
            del suite.running[event.id]
            if suite.running:
                return
            if suite.submitted%self._quality_batch_size==0:
                suite.resume_tick = worker.ticks + suite.spacing
            if suite.submitted == len(self._probes):
                del self._checks[version,worker.index]
                self._quality_passed += 1
                self._log("quality-pass")
                if version == self._active[0] and not self._checking(version):
                    self._renew_quality_window()
                if self._trial and self._trial[0] == version and not self._checking(version):
                    self._log("canary")

    def submit(self, *args, **kwargs):
        return self.workers[0].submit(*args, **kwargs)

    def cancel(self, key):
        return self.workers[0].cancel(key)

    def tick(self):
        return self.workers[0].tick()

    def _submit_on(self, worker, prompt, *args, **kwargs):
        return self._admit(worker, False, prompt, *args, **kwargs)

    def _admit(self, worker, base_only, prompt, /, *args, **kwargs):
        with self._lock:
            self._purge()
            if worker.failed:
                raise RuntimeError("replica unavailable")
            version = 0 if base_only else self._active[0]
            eligible = not base_only and self._trial and not self._checking(self._trial[0])
            if self._contracts and not base_only:
                # Choose once at admission. Unsupported canary requests must
                # neither consume a canary turn nor count toward promotion.
                key = None if kwargs.get("special") else contract_key(prompt)
                if version in self._contracts and key not in self._contracts[version].keys:
                    version = 0
                if eligible and self._trial[0] in self._contracts:
                    eligible = key in self._contracts[self._trial[0]].keys
            if eligible and worker.counter % self._every == 0:
                version = self._trial[0]
            limited = (self._quality_limit is not None and version != 0
                       and version == self._active[0])
            diverted = limited and self._quality_budget_used >= self._quality_limit
            if diverted:
                version = 0
            start = time.monotonic()
            key = worker.engine._submit(_local(version,worker), prompt, *args, **kwargs)
            worker.requests[key] = (version,start)
            # Charge only successful admissions across all replicas. A later
            # cancellation cannot undo work that may already have been seen.
            if limited:
                self._quality_eligible += 1
                worker.quality_eligible += 1
            if diverted:
                self._quality_diverted += 1
                worker.quality_diverted += 1
            elif limited:
                self._quality_budget_used += 1
                if self._quality_budget_used == self._quality_limit and not self._checking(version):
                    self._start_checks(version,periodic=True)
                    self._live_completed = 0
            if eligible:
                worker.counter += 1
            return key

    def _tick_on(self, worker):
        with self._lock:
            self._purge()
            self._schedule_checks(worker)
            internal = {key:v for (v,i),suite in self._checks.items()
                        if i == worker.index for key in suite.running}
        # A per-worker lock keeps request IDs stable while other workers serve,
        # stage or roll back. Native pins protect previously assigned versions.
        try:
            events = worker.engine.tick()
        except RuntimeError:
            with self._lock:
                for version in {v for v,_ in worker.requests.values()} | set(internal.values()):
                    self._rollback(version, "inference-error")
            raise
        with self._lock:
            self._purge()
            worker.ticks += 1
            now = time.monotonic()
            for version,start in worker.requests.values():
                if start is not None and (now-start)*1000 > self._max_p95:
                    self._rollback(version, "first-token-latency")
            public = []
            for event in events:
                if event.id in internal:
                    self._check_event(worker,internal[event.id],event)
                    continue
                public.append(event)
                version, _ = worker.requests[event.id]
                if event.finish:
                    worker.requests.pop(event.id)
                    if self._trial and self._trial[0] == version:
                        worker.healthy += 1
                    elif self._probes and version and version == self._active[0]:
                        self._live_completed += 1
                else:
                    worker.requests[event.id] = (version,None)
            if (self._trial and not self._checks
                    and all(not w.failed and w.healthy >= self._minimum for w in self.workers)):
                version,c,_ = self._trial
                self._trial = None
                self._fallback, self._active = self._active, (version,c.digest)
                self._fallback_path, self._active_path = self._active_path, c.path
                self._live_completed = 0
                self._invalidate("promote")
                self._renew_quality_window()
            if self._live_completed >= self._quality_every and not self._checking(self._active[0]):
                self._start_checks(self._active[0],periodic=True)
                self._live_completed = 0
            # With demand-aware prefill, wait until the next dispatch so
            # newly arrived public requests are included in the decision.
            if self._checks and self._quality_prefill_limit is None and not self._quality_decode_interval:
                self._schedule_checks(worker)
            return public

    def _status(self, worker=None):
        pending = any(worker is None or worker.index==i for _,i in self._checks)
        local = {} if worker is None else dict(worker_quality_eligible=worker.quality_eligible,
                                               worker_quality_diverted=worker.quality_diverted)
        return dict(**local, quality_eligible=self._quality_eligible,
                    version=self._active[1], canary=bool(self._trial and not self._checking(self._trial[0])),
                    quality_pending=pending, quality_budget_used=self._quality_budget_used,
                    quality_diverted=self._quality_diverted, quality_passed=self._quality_passed,
                    quality_failed=self._quality_failed, rollbacks=self._rollbacks)

    def stats(self):
        with self._lock:
            self._purge()
            if len(self.workers)==1:
                return {**self.workers[0].engine.stats(), **self._status(self.workers[0])}
            return {**self._status(), "workers":[{**w.engine.stats(), **self._status(w)} for w in self.workers]}


class LearningWorker:
    """Call on a trusted worker thread. No listener, daemon or HTTP training endpoint."""
    def __init__(self, deployment, executable, model, directory, evaluate, *,
                 batch_size=1, epochs=20, replay_keys=(), final_down_seed=None, training_threads=1,
                 protect=False, debug_select=False, capture_engine=None,
                 share_prefix=False, batch_suffixes=False, replay_windows=None, metal_replay=None, extended_replay=False, reuse_replay=False, metal_targets=None, pace_metal=False):
        if type(share_prefix) is not bool or (share_prefix and final_down_seed is None):
            raise ValueError("share_prefix requires final FFN training")
        if type(batch_suffixes) is not bool or (batch_suffixes and not share_prefix):
            raise ValueError("batch_suffixes requires a shared training prefix")
        self._share_prefix = share_prefix
        _check_extended_replay(extended_replay,share_prefix)
        _check_reuse(reuse_replay,share_prefix,metal_replay)
        _check_metal_targets(metal_targets)
        _check_pacing(pace_metal,metal_targets,metal_replay)
        if metal_targets is not None and final_down_seed is None:
            raise ValueError("Metal targets require final FFN training")
        self._metal_targets = metal_targets
        self._pace_metal = pace_metal
        self._reuse = reuse_replay
        self._extended = extended_replay
        self._batch_suffixes = batch_suffixes
        _check_training_threads(training_threads)
        if training_threads!=1 and final_down_seed is None:
            raise ValueError("thread override requires final FFN training")
        self._training_threads = training_threads
        if final_down_seed is not None and (type(final_down_seed) is not int
                                            or not 0 <= final_down_seed < 2**32 or epochs != 20):
            raise ValueError("invalid final FFN seed or incompatible epoch override")
        self._down_seed = final_down_seed
        self._replay = tuple(replay_keys)
        if type(protect) is not bool or (protect and (final_down_seed is not None
                                                      or epochs != 20 or not self._replay)):
            raise ValueError("protected output fitting needs replay and no epoch or final FFN override")
        if type(debug_select) is not bool or (debug_select and not protect):
            raise ValueError("debugger selection requires protection")
        self.debug_select = debug_select
        self.protect = protect
        self._source = deployment.workers[0].engine
        self._bound_runtime = False
        self._capture_engine = capture_engine
        if capture_engine is not None and not (protect and debug_select):
            raise ValueError("separate capture requires debugger-selected protection")
        if protect:
            self.layout = self._source.model_layout()
            if capture_engine is not None:
                # The solver captures features in CPU Q8 and float. Keep the
                # serving identity and require an identical, prefix-free mirror.
                mirror = capture_engine.model_layout()
                if (not mirror.cpu_fp32_kv or mirror.public_prefix_tokens
                        or self.layout.public_prefix_tokens or
                        replace(mirror, cpu_q8=self.layout.cpu_q8,
                                cpu_fp32_kv=self.layout.cpu_fp32_kv) != self.layout):
                    raise ValueError("capture and inference layouts differ")
                self.layout = mirror
            self.layout.validate_protection()
            self._check_source(model)
        if (not callable(evaluate) or (self._down_seed is not None and not self._replay)
                or type(batch_size) is not int
                or not 1 <= batch_size <= deployment._max_records-len(self._replay)
                or any(type(k) is not str for k in self._replay)
                or len(set(self._replay))!=len(self._replay)
                or type(epochs) is not int or not 1 <= epochs <= 100):
            raise ValueError("invalid evaluator or worker budget")
        if final_down_seed is None and (metal_replay is not None or replay_windows is not None):
            raise ValueError("replay windows and Metal replay require final FFN training")
        _check_replay_options(len(self._replay),replay_windows,metal_replay)
        self._windows = replay_windows
        self._formats = metal_replay
        self._deployment = deployment
        self._executable, self._model = executable, model
        self._directory, self._evaluate = Path(directory), evaluate
        self._batch_size, self._epochs = batch_size, epochs

    def _check_source(self, model):
        mirror = self._capture_engine
        if mirror is not None and (not mirror._handle or
                                   mirror._checkpoint_stamp != self._source._checkpoint_stamp):
            raise PermissionError("capture must use the served checkpoint")
        if (not self._source._handle or self._source._checkpoint_stamp is None
                or _checkpoint_stamp(model) != self._source._checkpoint_stamp):
            raise PermissionError("trainer must use the loaded checkpoint")

    def on_verified(self, repair):
        """Collect and process an eligible automatic batch. Idle or deferred returns None."""
        self._deployment.collect(repair)
        return self.poll()

    def poll(self):
        """Retry deferred work, rechecking mode, expiry, resource availability and parent."""
        d = self._deployment
        with d._lock:
            d._purge()
            if (d._mode not in ("assisted", "auto") or d._paused
                    or d._fit_busy() or len(d._pending) < self._batch_size):
                return None
            keys = tuple(d._pending)[:self._batch_size]
            revision, parent = d._revision, d._active_path
            if self._bound_runtime:
                self._check_source(self._model)
            if self.protect:
                if d._active[1] != BASE:
                    raise PermissionError("protected fitting requires the frozen base")
                # Include verified live successes in this scope alongside required anchors.
                guards = tuple(dict.fromkeys((*self._replay, *(k for k, r in d._records.items()
                                                                if r.replay_only))))
                d._authorized(revision, guards)
                self._check_source(self._model)
                projection = self.layout.plan_protection([d._records[k] for k in keys],
                                        [d._records[k] for k in guards])
                selection = None
                if self.debug_select:
                    projection = None
                    selection = (self.layout, {t for k in keys for t in d._records[k].ids[d._records[k].first:]})
        path = self._directory / (uuid.uuid4().hex + ".slie")
        try:
            fit = d.fit if self._down_seed is None else d.fit_final_down
            options = {"epochs": self._epochs} if self._down_seed is None else {"seed": self._down_seed, "training_threads": self._training_threads}
            if self._windows is not None:
                options["replay_windows"] = self._windows
            if self._formats is not None:
                options["metal_replay"] = self._formats
            if self._pace_metal:
                options["pace_metal"] = True
            if self._metal_targets is not None:
                options["metal_targets"] = self._metal_targets
            if self._reuse:
                options["reuse_replay"] = True
            if self._extended:
                options["extended_replay"] = True
            if self._share_prefix:
                options["share_prefix"] = True
                if self._batch_suffixes:
                    options["batch_suffixes"] = True
            if self.protect:
                c = d.fit_sequence(self._executable, self._model, path, keys,
                                   replay_keys=guards, _revision=revision, _projection=projection, _selection=selection)
            else:
                c = fit(self._executable, self._model, path, keys, **options,
                        parent=parent, replay_keys=self._replay, _revision=revision)
        except _FitBusy:
            return None
        # The evaluator must measure this exact artifact, independently of training data.
        if self.protect or self._bound_runtime:
            self._check_source(self._model)
        evidence = self._evaluate(c)
        if self.protect or self._bound_runtime:
            self._check_source(self._model)
        with d._lock:
            d._validate(c, evidence)
            automatic = d._mode == "auto"
        if automatic:
            d.stage(c, evidence)
        return c, evidence
