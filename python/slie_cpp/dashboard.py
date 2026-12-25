"""Read-only telemetry for the local HTTP dispatcher. No raw requests or trainer output."""
import asyncio
from collections import deque
from contextlib import suppress
import ipaddress
import json
import math
from pathlib import Path
import re
import time

from aiohttp import web

from .checkpoints import CheckpointPair

FIELDS = """active queued reserved capacity resident hits bytes_per_token batches processed
peak_batch peak_active pending_prefill cancelled_queued cancelled_prefill cancelled_decode
cancelled_prompt_tokens cancelled_generated_tokens""".split()
HEADERS = {"Cache-Control": "no-store", "X-Content-Type-Options": "nosniff",
           "Content-Security-Policy": "default-src 'none'; script-src 'unsafe-inline'; "
           "style-src 'unsafe-inline'; connect-src 'self'; frame-ancestors 'none'; base-uri 'none'"}


def worker_totals(rows, overload):
    """Sum comparable counters only. KV payload includes each pool's public slots."""
    fields = (*FIELDS, "accepted", "cancelled", "waiting", "limit",
              "http_jobs", "dispatch_pending", "dispatch_running", "cancel_pending",
              "buffered_events")
    total = {k: sum(r[k] for r in rows) for k in fields
             if k not in ("peak_batch", "peak_active", "bytes_per_token")
             and all(type(r.get(k)) is int for r in rows)}
    for key in ("reserved", "resident", "capacity"):
        if key in total and all(type(r.get("bytes_per_token")) is int for r in rows):
            total[key+"_mib"] = sum(r[key]*r["bytes_per_token"] for r in rows)/(1 << 20)
    total.update(overload, rejected=sum(overload.values()))
    return total


def local(request):
    peer = request.transport.get_extra_info("peername")
    if (not peer or not ipaddress.ip_address(peer[0]).is_loopback
            or not re.fullmatch(r"(localhost|127\.0\.0\.1|\[::1\])(:[0-9]+)?", request.host, re.I)
            or request.headers.get("Sec-Fetch-Site", "none") not in ("same-origin", "none")
            or any(k in request.headers for k in ("Forwarded", "X-Forwarded-For", "X-Forwarded-Host"))):
        raise web.HTTPForbidden()


def percentile(values):
    if values:
        return round(sorted(values)[math.ceil(.95*len(values))-1], 2)


class Monitor:
    def __init__(self):
        self.first = deque(maxlen=256)
        self.end = deque(maxlen=256)
        self.tokens = self.completed = 0

    def record(self, started, generated, finish):
        self.tokens += 1
        if generated == 1 or finish:
            ms = (time.monotonic()-started)*1000
            if generated == 1:
                self.first.append(ms)
            if finish:
                self.end.append(ms)
                self.completed += 1


def install(app, workers, overload, name, research=None, retry_monitor=None):
    page = Path(__file__).with_name("dashboard.html").read_bytes()
    monitor = Monitor()
    for worker in workers:
        worker.monitor = monitor
    controller = getattr(workers[0].engine, "controller", None)
    history = deque(maxlen=301)
    events = deque(maxlen=128)
    started = previous = time.monotonic()
    last_tokens = 0
    counters = {}
    payload = None

    async def sample():
        nonlocal previous, last_tokens, payload
        deployment = await asyncio.to_thread(controller.monitor_snapshot) if controller else None
        if deployment:
            # Never export arbitrary strings from a trainer in place of a checkpoint ID.
            def digest(value):
                return value if isinstance(value, str) and re.fullmatch("[a-f0-9]{64}", value) else None
            for key in ("version", "fallback", "trial"):
                deployment[key] = digest(deployment[key])
            deployment["audit"] = [(*r[:-1], digest(r[-1])) for r in deployment["audit"]]
            for fit in deployment["fits"]:
                fit.update(digest=digest(fit["digest"]), parent=digest(fit["parent"]))
            rollback = deployment["last_rollback"]
            if rollback:
                deployment["last_rollback"] = dict(rollback, restored=digest(rollback["restored"]),
                                                    withdrawn=digest(rollback["withdrawn"]))
        extra = {}
        if retry_monitor is not None:
            from .retry_monitor import RetryMonitor
            extra["verified_retries"] = RetryMonitor.snapshot(retry_monitor)
        if research is not None:
            from .research_feed import snapshot
            extra["research"] = await asyncio.to_thread(snapshot, research)
        rows = []
        for worker in workers:
            snapshot = worker.stats
            # A rollback can restore an idle pair without another dispatcher tick.
            if not worker.failed and isinstance(worker.engine, CheckpointPair):
                snapshot = await asyncio.to_thread(worker.engine.stats)
            rows.append(dict(
                {k: snapshot[k] for k in FIELDS if type(snapshot.get(k)) is int},
                accepted=worker.accepted, cancelled=worker.cancelled,
                failed=worker.failed or snapshot.get("checkpoint_failed", False),
                waiting=len(worker.pending), limit=worker.limit,
            ))
        total = worker_totals(rows, overload)
        total.update(failed=sum(r["failed"] for r in rows),
                     tokens=monitor.tokens, completed=monitor.completed, first_ms=percentile(monitor.first),
                     end_ms=percentile(monitor.end), first_samples=len(monitor.first), end_samples=len(monitor.end))
        now, stamp = time.monotonic(), time.time()
        total["rate"] = round((monitor.tokens-last_tokens)/max(.001, now-previous), 2)
        previous, last_tokens = now, monitor.tokens
        history.append([stamp, total["rate"], total.get("active"), total.get("queued"),
                        total.get("reserved_mib"), total.get("resident_mib"), total["first_ms"], total["end_ms"]])
        for k in ("accepted", "completed", "cancelled", "failed", *overload):
            change = total[k]-counters.get(k, 0)
            if change > 0:
                events.appendleft([stamp, change, "HTTP", k, None])
            counters[k] = total[k]
        payload = json.dumps(dict(model=name, at=stamp, uptime=int(now-started), total=total,
                                  workers=rows, deployment=deployment, events=list(events),
                                  history=list(history), **extra), allow_nan=False, separators=(",", ":")).encode()

    async def collect():
        while True:
            await asyncio.sleep(1)
            await sample()

    async def lifecycle(app):
        await sample()
        task = asyncio.create_task(collect())
        try:
            yield
        finally:
            task.cancel()
            with suppress(asyncio.CancelledError):
                await task

    async def view(request):
        local(request)
        return web.Response(body=page, content_type="text/html", charset="utf-8", headers=HEADERS)

    async def data(request):
        local(request)
        if time.monotonic()-previous > 5:
            raise web.HTTPServiceUnavailable()
        return web.Response(body=payload, content_type="application/json", headers=HEADERS)

    app.cleanup_ctx.append(lifecycle)
    app.router.add_get("/dashboard", view)
    app.router.add_get("/dashboard/data", data)
