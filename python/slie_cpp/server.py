"""Loopback OpenAI-compatible text server for supported text GGUFs."""
import argparse
import asyncio
import codecs
import json
import logging
import signal
import subprocess
import time
import uuid
from pathlib import Path
from contextlib import asynccontextmanager, contextmanager, ExitStack
from dataclasses import dataclass, field, replace

from aiohttp import web

from . import BusyError, Engine
from .deployment import Deployment, MODES, _Worker
from .checkpoints import CheckpointPair, CheckpointTickError
from .access import BearerAccess, LiveBearerAccess, admission, private_response, reload_on_hangup

DEFAULT_SYSTEM = "You are Qwen, created by Alibaba Cloud. You are a helpful assistant."


def _strict_json(raw):
    def unique(pairs):
        values = dict(pairs)
        if len(values) != len(pairs):
            raise ValueError("duplicate JSON field")
        return values

    try:
        return json.loads(raw, object_pairs_hook=unique)
    except (ValueError, RecursionError):
        raise ValueError("invalid JSON or UTF-8") from None


def chat_prompt(messages, *, generation=True, architecture="qwen2"):
    if not isinstance(messages, list) or not messages:
        raise ValueError("messages must be a nonempty list")
    parts = []
    gemma = architecture == "gemma3"
    system = ""
    for i, item in enumerate(messages):
        if not isinstance(item, dict) or set(item) != {"role", "content"}:
            raise ValueError("each message requires role and content only")
        role, text = item["role"], item["content"]
        if role not in ("user", "assistant", "system") or not isinstance(text, str):
            raise ValueError("expected text messages with user, assistant or system role")
        if "<|" in text and "|>" in text:
            raise ValueError("chat content cannot contain reserved control markers")
        if gemma:
            if any(marker in text for marker in ("<start_of_", "<end_of_", "<bos>", "<eos>", "<pad>", "<unk>")):
                raise ValueError("chat content cannot contain reserved control markers")
            if i == 0 and role == "system":
                system = text.strip() + "\n\n"
                continue
            if role != ("assistant" if len(parts) % 2 else "user"):
                raise ValueError("expected alternating user and assistant turns")
            speaker = "model" if role == "assistant" else "user"
            parts.append(f"<start_of_turn>{speaker}\n{system}{text.strip()}<end_of_turn>\n")
            system = ""
            continue
        if i == 0 and role != "system":
            parts.append(f"<|im_start|>system\n{DEFAULT_SYSTEM}<|im_end|>\n")
        parts.append(f"<|im_start|>{role}\n{text}<|im_end|>\n")
    if gemma:
        if generation and len(parts) % 2 != 1:
            raise ValueError("expected a final user message")
        return "".join(parts) + ("<start_of_turn>model\n" if generation else "")
    if generation:
        parts.append("<|im_start|>assistant\n")
    return "".join(parts)


def public_system_prefix(path):
    content = Path(path).read_bytes().decode("utf-8")
    if not content.strip():
        raise ValueError("public system message is empty")
    return chat_prompt([{"role":"system", "content":content}], generation=False)


def parse(data, chat, *, architecture="qwen2"):
    if not isinstance(data, dict):
        raise ValueError("expected a JSON object")
    allowed = {"model", "temperature", "seed", "stop", "stream", "stream_options", "max_tokens", "n"}
    allowed.update({"messages", "max_completion_tokens"} if chat else {"prompt"})
    if set(data) - allowed:
        raise ValueError("unsupported request parameter")
    stream = data.get("stream", False)
    if type(stream) is not bool or type(data.get("n", 1)) is not int or data.get("n", 1) != 1:
        raise ValueError("stream must be boolean and only n=1 is supported")
    options = data.get("stream_options", {})
    if (not isinstance(options, dict) or set(options) - {"include_usage"} or
            type(options.get("include_usage", False)) is not bool or (options and not stream)):
        raise ValueError("invalid stream_options")
    if "max_tokens" in data and "max_completion_tokens" in data:
        raise ValueError("use only one token limit")
    prompt = chat_prompt(data.get("messages"), architecture=architecture) if chat else data.get("prompt")
    if not isinstance(prompt, str) or not prompt:
        raise ValueError("a nonempty string prompt is required")
    prompt.encode("utf8")
    args = dict(prompt=prompt, special=chat, temperature=data.get("temperature", 0),
                seed=data.get("seed", 42),
                max_tokens=data.get("max_completion_tokens", data.get("max_tokens", 16)))
    stops = data.get("stop", [])
    if isinstance(stops, str):
        stops = [stops]
    if not isinstance(stops, list) or len(stops) > 4 or any(
            not isinstance(t, str) or not 1 <= len(t.encode()) <= 256 for t in stops):
        raise ValueError("expected up to four nonempty stop strings of at most 256 bytes")
    return args, stream, options.get("include_usage", False), tuple(t.encode() for t in stops)


@dataclass(eq=False)
class Job:
    args: dict
    accepted: asyncio.Future
    events: asyncio.Queue = field(default_factory=lambda: asyncio.Queue(64))
    stops: tuple = ()
    pending_bytes: bytes = b""
    key: int = 0
    cancelled: bool = False
    started: float = 0


    def filter_event(self, event):
        if not self.stops:
            return event
        text = self.pending_bytes + event.piece
        # Never emit a partial delimiter. The incremental decoder handles UTF-8 splits.
        start = min((i for stop in self.stops if (i := text.find(stop)) >= 0), default=None)
        if start is not None:
            return replace(event, piece=text[:start], finish="stop")
        keep = 0
        if not event.finish:
            for stop in self.stops:
                for n in range(min(len(text), len(stop)-1), keep, -1):
                    if text.endswith(stop[:n]):
                        keep = n
                        break
        self.pending_bytes = text[len(text)-keep:]
        return replace(event, piece=text[:len(text)-keep])


class _DispatchFull(BusyError):
    """The loopback dispatcher has no free job slot."""


class Dispatcher:
    """Only the pump calls the engine. Handlers never block the event loop on a tick."""
    def __init__(self, engine, limit):
        self.engine = engine
        self.limit = limit
        self.jobs = set()
        self.ready = asyncio.Event()
        self.pending = {}  # FIFO by insertion order, keyed by job identity
        self.running = {}
        self.cancel_keys = {}  # queued on the event loop, drained between ticks
        self.stopping = False
        self.failed = False
        self.quarantine = False
        self.accepted = 0
        self.stats = engine.stats()
        self.cancelled = 0
        self.monitor = None

    @asynccontextmanager
    async def request(self, args, stops):
        if self.failed:
            raise RuntimeError("worker unavailable")
        if self.stopping or len(self.jobs) >= self.limit:
            raise _DispatchFull("request queue full")
        job = Job(args, asyncio.get_running_loop().create_future(), stops=stops)
        if self.monitor:
            job.started = time.monotonic()
        self.jobs.add(job)
        self.pending[job] = None
        self.ready.set()
        try:
            await job.accepted
            yield job.events
        finally:
            self._mark_cancelled(job)
            self.jobs.discard(job)
            self.pending.pop(job, None)
            self.ready.set()

    def _mark_cancelled(self, job):
        job.cancelled = True
        if self.running.get(job.key) is job:
            self.cancel_keys[job.key] = None

    @staticmethod
    def abort(job):
        if not job.accepted.done():
            job.accepted.set_exception(RuntimeError("inference unavailable"))
        else:
            while not job.events.empty():
                job.events.get_nowait()
            job.events.put_nowait(None)

    async def supervise(self):
        try:
            await self.pump()
        except Exception as exc:
            logging.getLogger(__name__).error("Inference worker stopped (%s)",type(exc).__name__)
            # Never replay a partial stream. Quarantine this worker even if
            # cancellation itself fails, and wake all pending HTTP handlers.
            self.failed = True
            if isinstance(self.engine,_Worker):
                try:
                    await asyncio.to_thread(self.engine._failed)
                except Exception:
                    logging.getLogger(__name__).error("Replica cleanup failed")
            for job in list(self.jobs):
                self.abort(job)
            for key in list(self.running):
                try:
                    await asyncio.to_thread(self.engine.cancel, key)
                except Exception:
                    pass
            self.running.clear()
            self.cancel_keys.clear()
            self.pending.clear()
            # Avoid retaining a traceback with request data in a long-lived
            # failed task while the other replicas continue serving.
            return

    def _submit_and_snapshot(self, args):
        # Deployment stats can wait for other workers or an operator holding
        # the controller lock. Keep that wait on the same thread as submit.
        try:
            key = self.engine.submit(**args)
        except (ValueError, RuntimeError) as exc:
            if self.quarantine and not isinstance(exc, (ValueError, BusyError)):
                raise
            return None, exc
        try:
            return key, self.engine.stats()
        except Exception:
            # The dispatcher has not registered this key yet.
            self.engine.cancel(key)
            raise

    def _tick_and_snapshot(self):
        try:
            events = self.engine.tick()
        except CheckpointTickError as failure:
            return failure, self.engine.stats()
        except RuntimeError:
            if self.quarantine:
                raise
            return None, self.engine.stats()
        return events, self.engine.stats()

    def _cancel_keys(self, keys):
        # Only immutable IDs cross the thread boundary. Each cancel still
        # passes through the worker's version and reservation accounting.
        for key in keys:
            self.engine.cancel(key)

    async def _drain_cancelled(self):
        keys = tuple(self.running if self.stopping else self.cancel_keys)
        if keys:
            await asyncio.to_thread(self._cancel_keys, keys)
            self.cancelled += len(keys)
            for key in keys:
                self.cancel_keys.pop(key, None)
                job = self.running.pop(key)
                if self.stopping:
                    self.abort(job)

    async def pump(self):
        while True:
            # This unlocked deadline is only a wake hint. The controller
            # rechecks it under lock before scheduling a suite on all workers.
            due = self.engine.controller._quality_due_ns if isinstance(self.engine,_Worker) else None
            if due is None or self.ready.is_set():
                await self.ready.wait()
            else:
                delay = (due-time.monotonic_ns()) / 1e9
                if delay > 0:
                    try:
                        await asyncio.wait_for(self.ready.wait(),timeout=min(delay,86400))
                    except asyncio.TimeoutError:
                        pass
            self.ready.clear()
            if await self._cycle():
                return

    async def _cycle(self):
        # Keep request and event references in a short-lived frame. The pump
        # can wait indefinitely for the next request after a terminal tick.
        await self._drain_cancelled()
        pending, self.pending = self.pending, {}
        for job in pending:
            if job.cancelled:
                continue
            if self.stopping:
                self.abort(job)
                continue
            key, snapshot = await asyncio.to_thread(self._submit_and_snapshot, job.args)
            if key is None:
                if not job.accepted.done():
                    job.accepted.set_exception(snapshot)
                continue
            job.key = key
            self.stats = snapshot
            if job.cancelled or job.accepted.cancelled() or self.stopping:
                await asyncio.to_thread(self.engine.cancel, job.key)
                self.cancelled += 1
                if self.stopping:
                    self.abort(job)
                continue
            self.accepted += 1
            self.running[job.key] = job
            job.accepted.set_result(None)
        # Other handlers may disconnect while native submits are in
        # flight. No new ID is registered here, so each pass shrinks
        # the running set. Release these slots before scheduling work.
        while self.cancel_keys and not self.stopping:
            await self._drain_cancelled()
        if self.stopping:
            # Shutdown may have started during a submit or cancellation.
            await self._drain_cancelled()
            for job in self.pending:
                self.abort(job)
            self.pending.clear()
            suspend = getattr(self.engine, "_suspend_quality_checks", None)
            if suspend:
                await asyncio.to_thread(suspend)
            return True
        if not self.running and isinstance(self.engine,_Worker):
            # An operator thread or a different worker may have scheduled
            # a private probe while this dispatcher was idle.
            self.stats = await asyncio.to_thread(self.engine.stats)
        if self.running or self.stats.get("quality_pending"):
            events, self.stats = await asyncio.to_thread(self._tick_and_snapshot)
            if isinstance(events, CheckpointTickError):
                for key in events.failed:
                    self.cancel_keys.pop(key, None)
                    self.abort(self.running.pop(key))
                events = events.events
            if events is None:
                for job in self.running.values():
                    self.abort(job)
                    self._mark_cancelled(job)
                events = []
            for event in events:
                job = self.running[event.id]
                filtered = job.filter_event(event)
                if filtered.finish and not event.finish:
                    await asyncio.to_thread(self.engine.cancel, job.key)
                    self.stats = await asyncio.to_thread(self.engine.stats)
                event = filtered
                if job.events.full():
                    self.abort(job)
                    self._mark_cancelled(job)
                elif not job.cancelled:
                    if self.monitor:
                        self.monitor.record(job.started, event.generated, event.finish)
                    job.events.put_nowait(event)
                if event.finish:
                    # A disconnect may race the last token during a native tick.
                    self.cancel_keys.pop(event.id, None)
                    del self.running[event.id]
        elif not isinstance(self.engine, _Worker):
            self.stats = await asyncio.to_thread(self.engine.stats)
        if self.running or self.stats.get("quality_pending"):
            self.ready.set()
        return False


def error(status, message, kind="invalid_request_error"):
    return web.json_response({"error": {"message": message, "type": kind,
                                        "param": None, "code": None}}, status=status)


async def respond(request, queue, chat, stream, include_usage, model, record_write=None, observation=None):
    base = dict(id=("chatcmpl-" if chat else "cmpl-") + uuid.uuid4().hex,
                created=int(time.time()), model=model,
                object=("chat.completion.chunk" if stream else "chat.completion")
                if chat else "text_completion")
    decoder = codecs.getincrementaldecoder("utf-8")("replace")
    parts = []
    response = web.StreamResponse(headers={"Content-Type": "text/event-stream",
                                           "Cache-Control": "no-cache"})

    async def send(choices, *, visible_token=None, **extra):
        chunk = {**base, "choices": choices, **extra}
        if include_usage:
            chunk.setdefault("usage", None)
        payload = b"data: " + json.dumps(chunk).encode() + b"\n\n"
        if record_write is not None and visible_token is not None:
            record_write(visible_token, time.monotonic())
        await asyncio.wait_for(response.write(payload), 10)

    if stream:
        await response.prepare(request)
        if chat:
            await send([dict(index=0, delta={"role": "assistant", "content": ""}, finish_reason=None)])
    while True:
        event = await queue.get()
        if event is None:
            if stream:
                if observation is not None:
                    observation.overflow = True
                response.force_close()
                return response
            return error(503, "inference unavailable", "server_error")
        if observation is not None:
            observation.append(event.piece)
        piece = decoder.decode(event.piece, final=bool(event.finish))
        if not stream:
            parts.append(piece)
        elif piece:
            payload = {"delta": {"content": piece}} if chat else {"text": piece, "logprobs": None}
            await send([dict(index=0, finish_reason=None, **payload)], visible_token=event.generated)
        if event.finish:
            break
    usage = dict(prompt_tokens=event.prompt_tokens, completion_tokens=event.generated,
                 total_tokens=event.prompt_tokens + event.generated)
    if event.cached_tokens is not None:
        usage["prompt_tokens_details"] = {"cached_tokens": event.cached_tokens}
    choice = dict(index=0, finish_reason=event.finish)
    if stream:
        choice.update({"delta": {}} if chat else {"text": "", "logprobs": None})
        await send([choice])
        if include_usage:
            await send([], usage=usage)
        await response.write(b"data: [DONE]\n\n")
        return response
    text = "".join(parts)
    choice.update({"message": {"role": "assistant", "content": text}} if chat
                  else {"text": text, "logprobs": None})
    return web.json_response({**base, "choices": [choice], "usage": usage})


DISPATCH = web.AppKey("dispatcher", Dispatcher)


class ReplicaRouter:
    """Event-loop-local routing. Every worker serves the same immutable base."""
    def __init__(self, workers, routing_weight=0):
        if type(routing_weight) is not int or routing_weight < 0:
            raise ValueError("expected nonnegative routing weight")
        if routing_weight and any("pending_prefill" not in w.stats for w in workers):
            raise ValueError("rebuild slie_engine for prompt routing")
        self.routing_weight = routing_weight
        self.workers = tuple(workers)
        self.cursor = 0
        for worker in self.workers:
            worker.quarantine = True

    def select(self):
        best = None
        healthy = False
        for offset in range(len(self.workers)):
            index = (offset+self.cursor) % len(self.workers)
            worker = self.workers[index]
            if worker.failed or worker.stopping:
                continue
            healthy = True
            jobs = len(worker.jobs)
            if jobs >= worker.limit:
                continue
            # Include pending handlers before the native counters catch up.
            # Prefer less reserved KV when the number of jobs ties.
            score = jobs
            if self.routing_weight:
                score = jobs*self.routing_weight + worker.stats["pending_prefill"]
            # First equal key wins because traversal starts at the rotating cursor.
            key = (score, jobs, worker.stats["reserved"])
            if best is None or key < best:
                best, selected = key, index
        if not healthy:
            raise RuntimeError("no healthy replicas")
        if best is None:
            raise _DispatchFull("request queue full")
        index = selected
        self.cursor = (index+1) % len(self.workers)
        return self.workers[index]

    @asynccontextmanager
    async def request(self, args, stops):
        # Selection and insertion into jobs happen before the first suspension.
        async with self.select().request(args, stops) as events:
            yield events


ROUTER = web.AppKey("replicas", ReplicaRouter)


def create_app(engine, name="qwen", limit=160, *, routing_weight=0, dashboard=False,
               research=None, retry_monitor=None, access=None, tenant_limit=None, learning=None):
    if learning is not None:
        from .learning_runtime import LearningRuntime
        if not isinstance(learning, LearningRuntime) or learning.serving is not engine or access is not None:
            raise ValueError("learning requires the matching trusted local deployment")
    engines = engine.workers if isinstance(engine, Deployment) else [engine]
    return _worker_app(engines, name, limit, routing_weight=routing_weight, dashboard=dashboard,
                       research=research, retry_monitor=retry_monitor, access=access, tenant_limit=tenant_limit, learning=learning)


def _worker_app(engines, name, limit, *, routing_weight=0, write_observer=None, dashboard=False,
                research=None, retry_monitor=None, access=None, tenant_limit=None, learning=None):
    if not engines or limit < 1 or len({id(e) for e in engines}) != len(engines):
        raise ValueError("expected distinct workers and positive capacity")
    native = getattr(engines[0], "engine", engines[0])
    architecture = "qwen2"
    if isinstance(native, Engine) and hasattr(getattr(native, "_lib", None), "slie_get_model_layout"):
        architecture = native.model_layout().architecture
    # Count each HTTP 429 at its source, including refusals before worker selection.
    overload = dict(rejected_tenant=0, rejected_dispatch=0, rejected_queue=0,
                    rejected_pending=0, rejected_other=0)
    app = web.Application(client_max_size=128 * 1024)
    shared_pair = any(isinstance(e, CheckpointPair) and e.shared_serving for e in engines)
    if shared_pair and (access is None or len(engines) != 1 or type(engines[0]) is not CheckpointPair
                        or research is not None):
        raise ValueError("shared checkpoint serving requires one authenticated pair without research hooks")
    if access is not None:
        if (learning is not None or (not shared_pair and any(type(e) is not Engine for e in engines))
                or write_observer is not None or retry_monitor is not None):
            raise ValueError("authenticated sharing requires frozen base engines without private observers")
        app.middlewares.append(admission(access, tenant_limit, overload=overload))
        app.on_response_prepare.append(private_response)
    elif tenant_limit is not None:
        raise ValueError("tenant limit requires authentication")
    plain_only = any(getattr(e, "frozen_only", False) is True for e in engines)
    if plain_only and learning is not None:
        raise ValueError("model supports frozen inference only")
    workers = [Dispatcher(engine, limit) for engine in engines]
    if len(workers) == 1:
        if routing_weight:
            raise ValueError("prompt routing requires multiple workers")
        dispatcher = app[DISPATCH] = workers[0]
    else:
        dispatcher = app[ROUTER] = ReplicaRouter(workers, routing_weight)
    model = dict(id=name, object="model", created=int(time.time()), owned_by="local")

    async def lifecycle(app):
        loop = asyncio.get_running_loop()
        for worker in workers:
            if isinstance(worker.engine,_Worker):
                with worker.engine.controller._lock:
                    worker.engine.wake = lambda w=worker: loop.call_soon_threadsafe(w.ready.set)
                    worker.ready.set()
        if learning is not None:
            learning.start()
        tasks = [asyncio.create_task(worker.supervise()) for worker in workers]
        try:
            yield
        finally:
            for worker in workers:
                if isinstance(worker.engine,_Worker):
                    with worker.engine.controller._lock:
                        worker.engine.wake = None
                worker.stopping = True
                worker.ready.set()
            await asyncio.gather(*tasks)
            if learning is not None:
                await learning.close()

    async def models(request):
        return web.json_response(dict(object="list", data=[model]))


    async def metrics(request):
        async def sample(worker):
            if worker.failed:
                return dict(healthy=False, accepted=worker.accepted, cancelled=worker.cancelled)
            snapshot = await asyncio.to_thread(worker.engine.stats)
            return {**snapshot, "cancelled": worker.cancelled,
                    "healthy": not snapshot.get("checkpoint_failed", False), "accepted": worker.accepted,
                    "http_jobs": len(worker.jobs), "dispatch_pending": len(worker.pending),
                    "dispatch_running": len(worker.running), "cancel_pending": len(worker.cancel_keys),
                    "buffered_events": sum(job.events.qsize() for job in worker.jobs)}
        if len(workers) == 1:
            worker = workers[0]
            data = await sample(worker)
        else:
            from .dashboard import worker_totals

            rows = await asyncio.gather(*(sample(w) for w in workers))
            total = worker_totals(rows, overload)
            total.update(healthy=all(r["healthy"] for r in rows),
                         failed=sum(not r["healthy"] for r in rows),
                         limit=sum(w.limit for w in workers))
            data = dict(workers=rows, total=total)
        if learning is not None:
            data["learning_runtime"] = learning.snapshot()
        return web.json_response({**data, **overload, "rejected": sum(overload.values())})

    async def complete(request):
        chat = request.path == "/v1/chat/completions"
        if chat and plain_only:
            return error(400, "this model supports /v1/completions only")
        try:
            data = await request.json(loads=_strict_json)
            args, stream, usage, stops = parse(data, chat, architecture=architecture)
        except web.HTTPRequestEntityTooLarge:
            return error(413, "request too large")
        except (UnicodeError, json.JSONDecodeError, RecursionError):
            return error(400, "invalid JSON or UTF-8")
        except ValueError as exc:
            return error(400, str(exc))
        if data.get("model") != name:
            return error(404, "model not found")
        try:
            observation = learning.begin(args, stops) if learning is not None else None
            async with dispatcher.request(args, stops) as queue:
                record = write_observer(args["prompt"]) if write_observer else None
                response = await respond(request, queue, chat, stream, usage, name, record, observation)
                if observation is not None and response.status == 200:
                    learning.complete(observation)
                return response
        except BusyError as exc:
            if isinstance(exc, _DispatchFull):
                key = "rejected_dispatch"
            else:
                key = {"request queue full": "rejected_queue",
                       "pending token budget full": "rejected_pending"}.get(str(exc), "rejected_other")
            overload[key] += 1
            return error(429, "request queue full", "rate_limit_error")
        except ValueError as exc:
            return error(400, str(exc))
        except (ConnectionError, asyncio.TimeoutError):
            if request.transport:
                request.transport.close()
            raise asyncio.CancelledError from None
        except RuntimeError:
            return error(503, "inference unavailable", "server_error")

    app.cleanup_ctx.append(lifecycle)
    if retry_monitor is not None:
        from .retry_monitor import RetryMonitor
        if type(retry_monitor) is not RetryMonitor or not dashboard:
            raise ValueError("retry_monitor requires a RetryMonitor and dashboard")
    if research is not None and not dashboard:
        raise ValueError("research requires dashboard")
    if dashboard:
        from .dashboard import install
        install(app, workers, overload, name, research, retry_monitor)
    app.router.add_get("/v1/models", models)
    app.router.add_get("/metrics", metrics)
    app.router.add_post("/v1/completions", complete)
    app.router.add_post("/v1/chat/completions", complete)
    return app


@contextmanager
def local_engines(path, replicas, *, metal_prefixes=(), **options):
    """Build identical workers in one trust scope. Release partial loads on error."""
    if type(replicas) is not int or replicas < 1:
        raise ValueError("expected at least one replica")
    def identity():
        stat = Path(path).stat()
        return stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns
    expected = identity()
    with ExitStack() as stack:
        engines = []
        for _ in range(replicas):
            worker = engines[0].replica() if engines else Engine(path, **options)
            engines.append(stack.enter_context(worker))
            if len(engines)==1:
                for text in metal_prefixes:
                    worker.add_metal_prefix(text)
            if identity() != expected:
                raise RuntimeError("model changed during worker startup")
        yield engines


def load_claims(deployment, path, cli):
    """Offline operator input only. Supplying this file attests local consent for one hour."""
    from .proof_intake import motion_lesson
    with path.open("rb") as f:
        raw = f.read(65537)
    if len(raw)>65536:
        raise ValueError("claim file too large")
    claims = _strict_json(raw)
    if type(claims) is not list or len(claims)>128:
        raise ValueError("expected at most 128 claims")
    seen = set()
    accepted = 0
    deadline = time.time()+3600
    for proposal in claims:
        lesson = motion_lesson(proposal)
        if lesson is None or lesson in seen:
            continue
        seen.add(lesson)
        accepted += deployment.collect_claim(proposal, cli.resolve(strict=True), scope="local",
                                             expires=deadline, consent=True) is not None
    return accepted


def load_learning_provider(spec, deployment, model):
    """Only an operator CLI option may name executable local Python code."""
    from importlib import import_module
    from .learning_runtime import LearningRuntime

    module, _, name = spec.partition(":")
    if not name.isidentifier() or not all(part.isidentifier() for part in module.split(".")):
        raise ValueError("expected module:factory")
    factory = getattr(import_module(module), name)
    runtime = factory(deployment, Path(model))
    if not isinstance(runtime, LearningRuntime) or runtime.deployment is not deployment:
        raise ValueError("provider returned an unrelated runtime")
    return runtime


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path")
    parser.add_argument("--name", default="qwen")
    parser.add_argument("--learning-mode", choices=MODES, default="off",
                        help="local controller policy only, training requires a configured host worker")
    parser.add_argument("--learning-provider", metavar="MODULE:FACTORY",
                        help="trusted local Python runtime factory for opted-in public completions")
    parser.add_argument("--consented-claims", type=Path,
                        help="local operator-approved JSON proposals, no chat collection")
    parser.add_argument("--proof-cli", type=Path, help="trusted native slie executable for local probes")
    parser.add_argument("--auth-file", type=Path, help="require bearer keys from a trusted JSON digest file")
    parser.add_argument("--reload-auth", action="store_true",
                        help="reload --auth-file on SIGHUP and cancel revoked requests")
    parser.add_argument("--tenant-limit", type=int, help="maximum simultaneous HTTP generations per tenant across replicas")
    parser.add_argument("--port", type=int, default=8080)
    parser.add_argument("--dashboard", action="store_true", help="enable read-only local /dashboard")
    parser.add_argument("--backend", choices=("cpu", "metal", "cuda", "hip"), default="cpu")
    parser.add_argument("--routing-weight", type=int, default=0,
                        help="prefill positions per outstanding job for routing, 0 uses job count")
    parser.add_argument("--replicas", type=int, default=1,
                        help="local workers sharing immutable weights, each with its own KV, concurrency and queue limits")
    parser.add_argument("--slots", type=int, default=1_000_000)
    parser.add_argument("--kv-format", choices=("fp32", "fp16", "bf16", "int8", "int4", "fp8_e4m3fn"), default="fp32")
    parser.add_argument("--kv-mib", type=int, default=1024)
    parser.add_argument("--concurrency", type=int, default=32,
                        help="active requests per worker, subject to KV capacity (CPU and Metal time-slice above 64, CUDA/HIP max 64)")
    parser.add_argument("--prompt-lead-us", type=int, default=argparse.SUPPRESS,
                        help="queue priority per extra private prompt page in microseconds (requires --max-bypasses)")
    parser.add_argument("--last-slot-min", type=int, default=argparse.SUPPRESS,
                        help="minimum uncached prompt tokens for the final waiting slot (zero disables)")
    parser.add_argument("--pending-limit", type=int, default=argparse.SUPPRESS,
                        help="maximum pending private prompt tokens per worker (zero disables)")
    parser.add_argument("--max-bypasses", type=int, default=0,
                        help="later admissions allowed past each waiting request (0 keeps FIFO)")
    parser.add_argument("--metal-adaptive-prefill", action="store_true",
                        help="allow one extra long prompt chunk on mixed Metal steps")
    parser.add_argument("--metal-backfill", action="store_true",
                        help="let later active prompts use spare Metal prefill budget")
    parser.add_argument("--metal-tiled-prompts", action="store_true",
                        help="tile batches of short Metal prompts (may change scores and output)")
    parser.add_argument("--metal-join-pages", action="store_true",
                        help="experimentally combine intermediate pages with tiled Metal prompts")
    parser.add_argument("--metal-prefill-pages", type=int, choices=(1,2,3,4,8),
                        help="pages per lone prompt (default 1). Eight pages applies only to intermediate work")
    parser.add_argument("--prefer-short-prompts", action="store_true", default=argparse.SUPPRESS,
                        help="CPU only, finish short prompts early when sharing prompt work with long inputs")
    parser.add_argument("--mixed-target", type=int, default=0,
                        help="CPU target for prompt plus decode positions in mixed ticks (2..64, 0 disables)")
    parser.add_argument("--decode-reserve", type=int, default=0,
                        help="protect 1..63 decode positions above 64 active CPU requests (0 disables)")
    parser.add_argument("--decode-prefill-budget", type=int, default=0,
                        help="extra prompt cap while streams decode (0 disables, Metal 32 or 64..4096)")
    parser.add_argument("--prefill-budget", type=int, default=0,
                        help="private prompt positions per tick (0 defaults, CPU/CUDA/HIP 1..64, Metal 64..4096)")
    parser.add_argument("--queue", type=int, default=128)
    parser.add_argument("--http-limit", type=int,
                        help="outstanding HTTP generation jobs per worker, defaults to concurrency + queue")
    parser.add_argument("--public-snapshot", type=Path,
                        help="create or restore a trusted local CPU or Metal public KV snapshot")
    public = parser.add_mutually_exclusive_group()
    public.add_argument("--public-prefix", default="")
    parser.add_argument("--metal-prefix-file", action="append", type=Path, default=[],
                        help="pin trusted public UTF-8 text with 1..63 tokens beyond any shared pages, repeatable")
    public.add_argument("--public-system-file", type=Path,
                        help="warm the Qwen chat prefix for a public UTF-8 system message")
    parser.add_argument("--dashboard-research", type=Path, help="local experiment summary JSON")
    args = parser.parse_args()
    if args.reload_auth and (not args.auth_file or not hasattr(signal, "SIGHUP")):
        parser.error("--reload-auth requires --auth-file and SIGHUP support")
    if args.auth_file and args.learning_mode != "off":
        parser.error("authenticated multi-tenant serving requires frozen engines")
    if args.learning_provider and (args.learning_mode == "off" or args.consented_claims):
        parser.error("a learning provider requires an enabled mode and its own intake queue")
    if bool(args.consented_claims) != bool(args.proof_cli):
        parser.error("--consented-claims and --proof-cli must be used together")
    if args.consented_claims and args.learning_mode == "off":
        parser.error("claim intake requires an enabled local learning mode")
    if args.tenant_limit is not None and (not args.auth_file or args.tenant_limit < 1):
        parser.error("--tenant-limit must be positive and requires --auth-file")
    try:
        policy = LiveBearerAccess if args.reload_auth else BearerAccess
        access = policy.load(args.auth_file) if args.auth_file else None
    except ValueError as exc:
        parser.error(str(exc))
    if args.dashboard_research and not args.dashboard:
        parser.error("--dashboard-research requires --dashboard")
    http_limit = args.concurrency + args.queue
    if args.http_limit is not None:
        if not 1 <= args.http_limit <= http_limit:
            parser.error("--http-limit must be between 1 and concurrency + queue")
        http_limit = args.http_limit
    if not 0 <= getattr(args,"pending_limit",0) < 2**64:
        parser.error("--pending-limit must be uint64")
    minimum=getattr(args,"last_slot_min",0)
    if not 0<=minimum<2**32 or (minimum and args.queue<1):
        parser.error("--last-slot-min must be uint32 and requires a positive queue when enabled")
    if getattr(args,"pending_limit",0) and args.pending_limit<minimum:
        parser.error("--pending-limit below --last-slot-min")
    lead=getattr(args,"prompt_lead_us",0)
    if not 0<=lead<2**32 or (lead and not args.max_bypasses):
        parser.error("--prompt-lead-us must be uint32 and requires positive --max-bypasses when enabled")
    if not 0 <= args.max_bypasses < 2**32:
        parser.error("max bypasses must fit an unsigned 32-bit integer")
    if args.routing_weight < 0 or (args.routing_weight and args.replicas < 2):
        parser.error("routing weight must be nonnegative and requires replicas when enabled")
    if args.metal_prefix_file and (args.backend!="metal" or args.public_snapshot or args.public_system_file):
        parser.error("--metal-prefix-file requires Metal without a public snapshot or system file")
    prefix = args.public_prefix
    if args.public_system_file:
        try:
            prefix = public_system_prefix(args.public_system_file)
        except (OSError, ValueError) as exc:
            parser.error(str(exc))
    with ExitStack() as stack:
        try:
            engines = stack.enter_context(local_engines(args.path, args.replicas, backend=args.backend,
                    slots=args.slots, kv_bytes=args.kv_mib << 20, concurrency=args.concurrency,
                    last_slot_min=minimum, queue_limit=args.queue, pending_limit=getattr(args,"pending_limit",0), max_bypasses=args.max_bypasses, prompt_lead_us=getattr(args,"prompt_lead_us",0),
                    metal_adaptive_prefill=getattr(args,"metal_adaptive_prefill",False),
                    metal_backfill=args.metal_backfill, metal_tiled_prompts=args.metal_tiled_prompts,
                    metal_prefill_pages=args.metal_prefill_pages, metal_join_pages=args.metal_join_pages,
                    prefer_short_prompts=getattr(args,"prefer_short_prompts",False),
                    mixed_target=getattr(args,"mixed_target",0),
                    decode_reserve=getattr(args,"decode_reserve",0),
                    decode_prefill_budget=args.decode_prefill_budget, prefill_budget=args.prefill_budget,
                    metal_prefixes=(p.read_bytes().decode("utf-8") for p in args.metal_prefix_file),
                    public_prefix=prefix, public_prefix_special=bool(args.public_system_file),
                    kv_format=args.kv_format, public_snapshot=args.public_snapshot))
        except (OSError, ValueError, RuntimeError) as exc:
            parser.error(("--metal-prefix-file: " if args.metal_prefix_file else "")+str(exc))
        engine = engines[0]
        if getattr(engine, "frozen_only", False) is True and args.learning_mode != "off":
            parser.error("model supports frozen inference only")
        if engine.snapshot_restored is not None:
            print("Public KV snapshot", "restored" if engine.snapshot_restored else "created", flush=True)
        if args.public_system_file and engine.model_layout().architecture == "gemma3":
            parser.error("Gemma folds system messages into the first user turn. Use chat messages instead.")
        if args.public_system_file and not engine.stats()["resident"]:
            parser.error("public system message is shorter than one cache page")
        options = dict(routing_weight=args.routing_weight, dashboard=args.dashboard,
                       research=args.dashboard_research)
        if access is None:
            deployment = Deployment(engine, "local", replicas=engines[1:], mode=args.learning_mode)
            if args.consented_claims:
                try:
                    count = load_claims(deployment, args.consented_claims, args.proof_cli)
                except (OSError, ValueError, PermissionError, RuntimeError, subprocess.SubprocessError) as exc:
                    parser.error("claim intake failed ("+type(exc).__name__+")")
                print(f"Local learning mode {args.learning_mode}, verified repairs collected {count}", flush=True)
            if args.learning_provider:
                try:
                    options["learning"] = load_learning_provider(args.learning_provider, deployment, args.path)
                except (AttributeError, ImportError, OSError, ValueError, RuntimeError, TypeError) as exc:
                    parser.error("learning provider failed ("+type(exc).__name__+")")
            app = create_app(deployment, args.name, http_limit, **options)
        else:
            app = _worker_app(engines, args.name, http_limit, access=access,
                              tenant_limit=args.tenant_limit, **options)
        if args.reload_auth:
            app.cleanup_ctx.append(reload_on_hangup(access, args.auth_file))
        if args.dashboard:
            print(f"Dashboard http://127.0.0.1:{args.port}/dashboard", flush=True)
        web.run_app(app, host="127.0.0.1", port=args.port, handler_cancellation=True,
                    access_log=None)


if __name__ == "__main__":
    main()
