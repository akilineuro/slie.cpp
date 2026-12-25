"""Optional HTTP access control for stateless shared inference."""

import asyncio
import hashlib
import json
import logging
import re
import secrets
import signal
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType

from aiohttp import web

_ID = re.compile(r"[a-zA-Z0-9_.-]{1,96}")
_BEARER = re.compile(r"Bearer ([A-Za-z0-9_-]{43})", re.ASCII | re.IGNORECASE)
_INFERENCE = frozenset(("/v1/chat/completions", "/v1/completions"))
_OPERATIONS = frozenset(("/metrics", "/dashboard", "/dashboard/data"))


@dataclass(frozen=True)
class Principal:
    tenant: str
    user: str
    role: str = "inference"

    def __post_init__(self):
        if not all(
            isinstance(x, str) and _ID.fullmatch(x) for x in (self.tenant, self.user)
        ) or self.role not in ("inference", "operator"):
            raise ValueError("invalid access principal")


IDENTITY = web.RequestKey("slie.principal", Principal)


def issue(principal):
    """Return a one-time plaintext credential and its non-secret config record."""
    if type(principal) is not Principal:
        raise ValueError("expected Principal")
    key = secrets.token_urlsafe(32)
    return key, dict(
        tenant=principal.tenant,
        user=principal.user,
        role=principal.role,
        sha256=hashlib.sha256(key.encode("ascii")).hexdigest(),
    )


def _unique(pairs):
    result = dict(pairs)
    if len(result) != len(pairs):
        raise ValueError("duplicate field")
    return result


class BearerAccess:
    """Read-only local key index. No filesystem, network or model call per lookup."""

    def __init__(self, records):
        if type(records) is not list or not records:
            raise ValueError("expected a nonempty list of key records")
        keys = {}
        for row in records:
            if type(row) is not dict or set(row) != {
                "sha256",
                "tenant",
                "user",
                "role",
            }:
                raise ValueError("invalid access record")
            digest = row["sha256"]
            if (
                type(digest) is not str
                or not re.fullmatch("[0-9a-f]{64}", digest)
                or digest in keys
            ):
                raise ValueError("invalid or duplicate key digest")
            keys[digest] = Principal(row["tenant"], row["user"], row["role"])
        self._keys = MappingProxyType(keys)

    @classmethod
    def load(cls, path):
        try:
            return cls(json.loads(Path(path).read_bytes(), object_pairs_hook=_unique))
        except (OSError, ValueError, RecursionError):
            raise ValueError("cannot read valid access configuration") from None

    def _lookup(self, headers):
        values = headers.getall("Authorization", ())
        match = _BEARER.fullmatch(values[0]) if len(values) == 1 else None
        if match:
            digest = hashlib.sha256(match[1].encode("ascii")).hexdigest()
            return digest, self._keys.get(digest)
        return None, None

    def resolve(self, headers):
        return self._lookup(headers)[1]


class LiveBearerAccess(BearerAccess):
    """Host-controlled policy for one event loop. No management HTTP route."""

    def __init__(self, records):
        super().__init__(records)
        self._loop = None
        self._requests = {}

    def _bind(self):
        loop = asyncio.get_running_loop()
        if self._loop is None:
            self._loop = loop
        if loop is not self._loop:
            raise RuntimeError("live access requires the serving event loop")

    def replace(self, policy):
        """Swap a fully validated snapshot and interrupt removed or changed grants."""
        if type(policy) is not BearerAccess:
            raise TypeError("expected a validated BearerAccess snapshot")
        self._bind()
        self._keys = policy._keys
        cancelled = 0
        for task, (digest, identity, transport) in tuple(self._requests.items()):
            if self._keys.get(digest) != identity:
                self._requests.pop(task)
                task.cancel()
                if transport is not None:
                    try:
                        transport.abort()
                    except OSError:
                        # A peer can disappear while other grants still need cancellation.
                        pass
                cancelled += 1
        return cancelled


def reload_on_hangup(access, path):
    """Install only in the CLI process. Serialize reads and coalesce signals."""

    async def lifecycle(app):
        loop = asyncio.get_running_loop()
        access._bind()
        pending = asyncio.Event()
        logger = logging.getLogger(__name__)

        async def reload_file():
            while True:
                await pending.wait()
                pending.clear()
                try:
                    policy = await asyncio.to_thread(BearerAccess.load, path)
                except ValueError:
                    logger.warning("Access reload rejected. Previous policy retained.")
                    continue
                if pending.is_set():
                    continue
                cancelled = access.replace(policy)
                logger.warning(
                    "Access reload applied. Interrupted requests %d.", cancelled
                )

        loop.add_signal_handler(signal.SIGHUP, pending.set)
        task = asyncio.create_task(reload_file())
        try:
            yield
        finally:
            loop.remove_signal_handler(signal.SIGHUP)
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)

    return lifecycle


def _error(status, message, kind):
    headers = {"Cache-Control": "no-store"}
    if status == 401:
        headers["WWW-Authenticate"] = 'Bearer realm="SLIE"'
    return web.json_response(
        dict(error=dict(message=message, type=kind, param=None, code=None)),
        status=status,
        headers=headers,
    )


async def private_response(request, response):
    # Includes SSE responses, which are already prepared when middleware returns.
    response.headers["Cache-Control"] = "private, no-store"


def admission(access, tenant_limit=None, *, overload=None):
    """Event-loop local counters across all workers in an application."""
    if not isinstance(access, BearerAccess):
        raise ValueError("expected BearerAccess")
    if tenant_limit is not None and (type(tenant_limit) is not int or tenant_limit < 1):
        raise ValueError("expected positive tenant limit")
    active = {}

    @web.middleware
    async def authenticate(request, handler):
        live = isinstance(access, LiveBearerAccess)
        if live:
            access._bind()
            digest, identity = access._lookup(request.headers)
        else:
            identity = access.resolve(request.headers)
        if identity is None:
            return _error(401, "bearer credential required", "authentication_error")
        if not live:
            return await dispatch(request, handler, identity)
        task = asyncio.current_task()
        access._requests[task] = digest, identity, request.transport
        try:
            return await dispatch(request, handler, identity)
        finally:
            access._requests.pop(task, None)

    async def dispatch(request, handler, identity):
        request[IDENTITY] = identity
        resource = request.match_info.route.resource
        route = resource.canonical if resource is not None else None
        if route in _OPERATIONS:
            if identity.role == "operator":
                return await handler(request)
        elif identity.role == "inference":
            if route == "/v1/models":
                return await handler(request)
            if route in _INFERENCE:
                if tenant_limit is None:
                    return await handler(request)
                tenant = identity.tenant
                n = active.get(tenant, 0)
                if n >= tenant_limit:
                    if overload is not None:
                        overload["rejected_tenant"] += 1
                    return _error(
                        429, "tenant request limit reached", "rate_limit_error"
                    )
                active[tenant] = n + 1
                try:
                    return await handler(request)
                finally:
                    active[tenant] -= 1
                    if not active[tenant]:
                        del active[tenant]
        return _error(403, "access denied", "permission_error")

    return authenticate
