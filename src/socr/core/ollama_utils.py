"""Lightweight Ollama helpers — no engine-framework dependencies."""

from __future__ import annotations

import base64
import logging
import os
import re
import socket
import threading
import time
from collections.abc import Callable
from typing import Any
from urllib.parse import unquote, urlsplit, urlunsplit

import httpx

logger = logging.getLogger(__name__)

#: GH-910: total wall-clock budget for the ``/api/tags`` listing. The retired
#: ``ollama list`` subprocess used 10s; kept so a slow-but-alive daemon is
#: treated as before. It is a TOTAL deadline (see ``_get_tags``), not httpx's
#: per-read timeout.
TAGS_CHECK_TIMEOUT_SEC = 10.0

#: #1254: Ollama's direct cloud API. It serves the same ``/api/*`` endpoints a local daemon
#: does, authenticated by an API key sent as a Bearer token, so a machine with internet and
#: the key needs no daemon (an HPC batch job, for one). The key is sent to THIS host only.
OLLAMA_CLOUD_ENDPOINT = "https://ollama.com"
#: The environment variable holding that key. Read at call time, never logged.
OLLAMA_API_KEY_ENV = "OLLAMA_API_KEY"
#: How a local daemon names a model it relays to the cloud (``glm-5.3-flash:cloud``,
#: ``gpt-oss:120b-cloud``). The direct cloud API lists the same model without it
#: (``glm-5.3-flash``, ``gpt-oss:120b``), so the suffix is what marks a cloud model.
_CLOUD_TAG_RE = re.compile(r"(?::cloud|-cloud)$")

_UNREACHABLE_MSG = "Ollama is not running or not installed"
_TIMEOUT_MSG = "Ollama did not respond (timeout)"

DEFAULT_OLLAMA_HOST = "http://localhost:11434"


def _bracket_bare_ipv6(candidate: str) -> str:
    """Bracket an unbracketed IPv6 literal in *candidate* (scheme optional).

    ``OLLAMA_HOST=::1`` is a spelling users and shell exports actually produce,
    and RFC 3986 requires the brackets: without them ``http://::1`` is not a
    URL, ``urlsplit`` cannot find a port in it, and httpx cannot connect to it.

    A host token is read as a bare IPv6 literal when it holds more than one
    colon and does not already start with ``[`` — one colon is a port
    (``gpu-node:9999``), more than one cannot be. That also brackets the
    ambiguous ``::1:11434``, which has no unambiguous reading: RFC 3986 says a
    port after an IPv6 literal needs the brackets, so this is treated as an
    address, not as address-plus-port.
    """
    scheme, sep, rest = candidate.partition("://")
    if not sep:
        scheme, rest = "http", candidate
    hostpart, slash, tail = rest.partition("/")
    # GH-976: ``user:pass@`` is not part of the host token. Its colon is not a
    # port separator, so counting it would bracket the credentials as if they
    # were an IPv6 literal. Set it aside, bracket only what follows the last
    # ``@``, and put it back untouched.
    userinfo, at, hostpart = hostpart.rpartition("@")
    if not hostpart.startswith("[") and hostpart.count(":") > 1:
        hostpart = f"[{hostpart}]"
    hostpart = f"{userinfo}{at}{hostpart}"
    return f"{scheme}://{hostpart}{slash}{tail}" if slash else f"{scheme}://{hostpart}"


def resolve_ollama_host(host: str | None = None) -> str:
    """The Ollama base URL this deployment actually uses (GH-222).

    Resolution order, most specific first: an explicit argument, then the
    ``OLLAMA_HOST`` environment variable, then the localhost default. The env
    var is the one the Ollama daemon and its official client already read, so
    a deployment that has pointed those at a remote or non-default host has
    already said where its backend lives — socr should not need to be told a
    second time, and must not silently disagree.

    Accepts the daemon's own bare ``host`` / ``host:port`` spelling as well as a
    full URL; a value with no scheme is read as ``http://``, and a bare IPv6
    literal is bracketed. A blank or whitespace-only env var is treated as unset
    rather than as an empty host.

    The port is filled in when the value omits it, because ``OLLAMA_HOST`` is
    very commonly spelled bare (``127.0.0.1``, ``gpu-node``) and the daemon
    itself supplies 11434 in that case.  Reading it literally would resolve to
    ``http://127.0.0.1`` — port 80 — and turn honouring the variable into a NEW
    way to probe the wrong place, which is the defect this function exists to
    remove rather than relocate.

    A value this cannot parse is returned unchanged rather than raising: the
    caller is a liveness probe on a failure path, and a malformed host must
    produce a failed probe, never an exception that loses the document.
    """
    candidate = (host or os.environ.get("OLLAMA_HOST") or "").strip()
    if not candidate:
        return DEFAULT_OLLAMA_HOST
    candidate = _bracket_bare_ipv6(candidate)
    try:
        parts = urlsplit(candidate)
        has_port = parts.port is not None
    except ValueError:  # malformed host or port — leave the value exactly as given
        # Never the raw value: it may carry URL userinfo (GH-976).
        logger.warning(
            "GH-222: cannot parse backend host %r; using it verbatim", safe_host_label(candidate)
        )
        return candidate
    if not has_port and parts.hostname:
        default_port = urlsplit(DEFAULT_OLLAMA_HOST).port
        parts = parts._replace(netloc=f"{parts.netloc}:{default_port}")
        candidate = urlunsplit(parts)
    return candidate


class TotalDeadlineExceeded(httpx.ReadTimeout, TimeoutError):
    """A call outlived its TOTAL wall-clock deadline (GH-968).

    Subclasses BOTH ``httpx.ReadTimeout`` (so every httpx caller's existing
    ``except httpx.TimeoutException`` / ``httpx.HTTPError`` classification keeps
    working: a rung maps it to ``RungResult(ok=False)``) and the builtin
    ``TimeoutError`` (so the urllib callers' ``except (URLError, TimeoutError,
    OSError)`` also catches it). No caller needed to change.
    """


def safe_host_label(host: str) -> str:
    """*host* with URL userinfo removed, for log lines, errors and labels.

    Keeps scheme, host and port (and a path, minus a trailing slash); drops
    ``user:password@``, the query and the fragment, any of which may carry a
    credential. Two hosts differing only in userinfo give the same string, so it
    is also a valid endpoint key.
    """
    host = host.strip().rstrip("/")
    try:
        parts = urlsplit(host)
    except ValueError:
        parts = None
    if parts is None or not parts.netloc:
        return host.rsplit("@", 1)[-1]
    netloc = parts.netloc.rsplit("@", 1)[-1]
    return urlunsplit((parts.scheme, netloc, parts.path.rstrip("/"), "", ""))


_SCHEME_RE = re.compile(r"[A-Za-z][A-Za-z0-9+.-]*://")


def redact_credentials(text: str) -> str:
    """*text* with the userinfo of every URL in it removed (GH-976).

    Structural, not a character class: for each ``scheme://``, the authority runs
    to the first ``/`` (or the next ``scheme://``, or the end of the text), and
    everything up to the LAST ``@`` inside it is userinfo. A password may hold any
    character httpx keeps (``'``, ``"``, ``%``, ``!``, a space, a raw ``@``), so
    no character may be assumed to end it. When the URL has no path the authority
    runs to the end of the text, so the redaction errs towards removing too much
    of the tail, never towards leaving a credential.

    For free text that may embed a request URL, notably ``str(httpx exception)``:
    ``raise_for_status`` writes ``... for url 'http://user:pass@host/api'``.
    """
    starts = [m for m in _SCHEME_RE.finditer(text)]
    out: list[str] = []
    pos = 0
    for i, m in enumerate(starts):
        if m.start() < pos:
            continue
        auth_start = m.end()
        limit = starts[i + 1].start() if i + 1 < len(starts) else len(text)
        slash = text.find("/", auth_start, limit)
        auth_end = slash if slash != -1 else limit
        at = text.rfind("@", auth_start, auth_end)
        if at == -1:
            continue
        out.append(text[pos:auth_start])
        pos = at + 1
    out.append(text[pos:])
    return "".join(out)


def split_userinfo(host: str) -> tuple[str, tuple[str, str] | None]:
    """``(host_without_userinfo, (user, password) | None)`` (GH-976).

    Credentials must not travel inside a request URL: httpx logs ``request.url``
    verbatim at INFO and puts it in error messages. Callers build the URL from
    the first element and send the second as HTTP Basic auth
    (:func:`ollama_endpoint`, :func:`urllib_auth_headers`). Userinfo is read
    structurally (up to the last ``@`` of the authority) and percent-decoded, the
    way httpx reads it from a URL. A host with no userinfo comes back unchanged.
    """
    scheme, sep, rest = host.partition("://")
    if not sep:
        return host, None
    slash = rest.find("/")
    authority, tail = (rest, "") if slash == -1 else (rest[:slash], rest[slash:])
    userinfo, at, hostpart = authority.rpartition("@")
    if not at:
        return host, None
    user, _, password = unquote(userinfo).partition(":")
    return f"{scheme}://{hostpart}{tail}", (user, password)


def ollama_api_key() -> str | None:
    """The Ollama cloud API key from the environment, or None (#1254)."""
    return os.environ.get(OLLAMA_API_KEY_ENV, "").strip() or None


def cloud_api_model(model: str) -> str | None:
    """The name the direct cloud API knows a cloud-tagged *model* by, else None (#1254)."""
    if not _CLOUD_TAG_RE.search(model):
        return None
    return _CLOUD_TAG_RE.sub("", model)


def route_ollama(host: str, model: str) -> tuple[str, str]:
    """``(host, model)`` a call for *model* should use (#1254).

    A cloud-tagged model goes to :data:`OLLAMA_CLOUD_ENDPOINT` under its cloud API name
    when an API key is set, so no daemon is needed; without a key, and for every local
    model, the call stays on *host* exactly as before. Only cloud models move: pointing
    ``OLLAMA_HOST`` itself at the cloud would also send local models there.
    """
    api_model = cloud_api_model(model)
    if api_model is not None and ollama_api_key() is not None:
        return OLLAMA_CLOUD_ENDPOINT, api_model
    return host, model


def _bearer_for(clean_host: str) -> dict[str, str]:
    """``{"Authorization": "Bearer ..."}`` when *clean_host* is the cloud endpoint and a
    key is set, else ``{}``. Any other host never receives the key."""
    key = ollama_api_key()
    if key is None or clean_host.rstrip("/") != OLLAMA_CLOUD_ENDPOINT:
        return {}
    return {"Authorization": f"Bearer {key}"}


def ollama_endpoint(
    host: str, path: str, *, strip_slash: bool = False
) -> tuple[str, dict[str, Any]]:
    """``(url, extra_kwargs)`` for ``httpx``: *host* + *path* without userinfo.

    ``extra_kwargs`` is ``{"auth": BasicAuth(...)}`` when *host* carried userinfo,
    ``{"headers": {"Authorization": "Bearer ..."}}`` when *host* is the cloud endpoint
    and an API key is set (#1254), and ``{}`` otherwise, so a call is
    ``httpx.get(url, **extra, timeout=...)`` and a host without credentials makes
    exactly the call it always did.

    ``strip_slash`` reproduces each call site's previous construction: sites that
    used ``host.rstrip('/') + path`` pass True, sites that used ``host + path``
    keep the default, so a credential-free URL is byte-identical to before.
    """
    clean, creds = split_userinfo(host)
    base = clean.rstrip("/") if strip_slash else clean
    extra: dict[str, Any] = {"auth": httpx.BasicAuth(*creds)} if creds else {}
    bearer = _bearer_for(clean)
    if bearer:
        extra["headers"] = bearer
    return f"{base}{path}", extra


def urllib_auth_headers(host: str) -> dict[str, str]:
    """``{"Authorization": "Basic ..."}`` for *host*'s userinfo, the Bearer header for
    the cloud endpoint with a key set (#1254), else ``{}``."""
    clean, creds = split_userinfo(host)
    if creds is None:
        return _bearer_for(clean)
    token = base64.b64encode(f"{creds[0]}:{creds[1]}".encode()).decode()
    return {"Authorization": f"Basic {token}"}


def raise_for_status_redacted(resp: httpx.Response) -> None:
    """``resp.raise_for_status()`` whose error text carries no URL credentials.

    Re-raises an ``httpx.HTTPStatusError`` of the same type (so every caller's
    ``except httpx.HTTPError`` still matches) with a redacted message, and drops
    the original from the chain, whose message holds the raw URL.
    """
    try:
        resp.raise_for_status()
    except httpx.HTTPStatusError as exc:
        raise httpx.HTTPStatusError(
            redact_credentials(str(exc)), request=exc.request, response=exc.response
        ) from None


#: GH-968 review: abandoned calls still running, one per label (endpoint). An
#: abandoned worker keeps its thread, socket and buffered response alive, so a
#: wedged endpoint hit repeatedly would pile them up. While one is outstanding a
#: new call to the same label fails fast instead of starting another (the #851
#: rule: never stack a second call on an unresponsive peer).
_OUTSTANDING: dict[str, threading.Thread] = {}
_OUTSTANDING_LOCK = threading.Lock()


def call_with_total_deadline(fn: Callable[[], Any], timeout: float, *, label: str = "") -> Any:
    """Run *fn* under a TOTAL wall-clock deadline of *timeout* seconds (GH-968).

    httpx/urllib timeouts are per-read/per-socket-op inactivity limits: a peer
    that trickles a byte (or a keepalive) every few seconds never trips them and
    the calling thread hangs indefinitely. *fn* runs in a daemon thread joined
    with *timeout*; an overrun is abandoned, not waited on, and cannot keep the
    process alive. Returns *fn*'s value; re-raises what *fn* raised; on overrun
    raises :class:`TotalDeadlineExceeded` naming *label* so the failure that
    surfaces (``RungResult.error``, a logged warning) identifies the call.

    At most ONE abandoned call per *label* is ever alive: while it is still
    running, a new call with the same label raises ``TotalDeadlineExceeded``
    ("previous call still outstanding") without starting a thread. Once the stray
    finishes, calls are allowed again.
    """
    what = label or "Ollama call"
    box: list[object] = []

    def _work() -> None:
        try:
            box.append(fn())
        except BaseException as exc:  # handed to the caller
            box.append(exc)

    with _OUTSTANDING_LOCK:
        stray = _OUTSTANDING.get(what)
        if stray is not None and stray.is_alive():
            raise TotalDeadlineExceeded(f"{what}: previous call still outstanding; not retried")
        # Register BEFORE starting: a concurrent same-label caller must see this
        # worker as outstanding, or all of them would start one and overwrite
        # each other's entries (untracked strays escape the cap).
        thread = threading.Thread(target=_work, daemon=True)
        _OUTSTANDING[what] = thread
        thread.start()
    thread.join(timeout)
    if box:
        with _OUTSTANDING_LOCK:
            if _OUTSTANDING.get(what) is thread:
                del _OUTSTANDING[what]
    else:
        logger.warning("%s exceeded its total deadline of %ss; abandoned", what, timeout)
        raise TotalDeadlineExceeded(f"{what} exceeded total deadline of {timeout}s")
    if isinstance(box[0], BaseException):
        raise box[0]
    return box[0]


def _call_within(fn: Callable[[], object], timeout: float) -> tuple[bool, object]:
    """Run *fn* in a daemon thread joined with *timeout*: ``(finished, value_or_exc)``.

    An overrun is abandoned, not waited on, and cannot keep the process alive.
    Anything *fn* raises comes back as the value (an exception instance) for the
    caller to re-raise or map; ``finished`` is False when the deadline expired.
    Untracked primitive (``_get_tags``); other callers use
    :func:`call_with_total_deadline`.
    """
    box: list[object] = []

    def _work() -> None:
        try:
            box.append(fn())
        except BaseException as exc:  # handed to the caller
            box.append(exc)

    thread = threading.Thread(target=_work, daemon=True)
    thread.start()
    thread.join(timeout)
    if not box:
        return False, None
    return True, box[0]


def _get_tags(host: str, timeout: float) -> httpx.Response | None:
    """``GET {host}/api/tags`` under a TOTAL deadline; ``None`` when it expires.

    httpx's ``timeout=`` is per-read inactivity, so a peer trickling bytes never
    trips it. The request runs in a daemon thread joined with *timeout* (the
    approach ``_resolve_within`` uses): an overrun is abandoned, not waited on,
    and cannot keep the process alive. No process is spawned. Transport errors
    propagate as ``httpx.HTTPError`` / ``OSError``.
    """
    url, extra = ollama_endpoint(host, "/api/tags")
    finished, value = _call_within(lambda: httpx.get(url, **extra, timeout=timeout), timeout)
    if not finished:
        return None
    if isinstance(value, BaseException):
        raise value
    return value  # type: ignore[return-value]


def _listed_model_names(resp: httpx.Response) -> set[str]:
    """Every ``name`` / ``model`` string listed by an ``/api/tags`` response."""
    # ``null`` is how older Ollama reports an empty store: nothing pulled,
    # so "not found", not "unreadable".
    models = resp.json()["models"]
    if models is None:
        models = []
    if not isinstance(models, list):
        raise TypeError(f"/api/tags 'models' is {type(models).__name__}, not a list")
    names: set[str] = set()
    for entry in models:
        for key in ("name", "model"):
            value = entry.get(key)
            if isinstance(value, str):
                names.add(value)
    return names


def check_ollama_model(model_name: str) -> str | None:
    """Return an error string if the model is not PULLED, or None if it is.

    GH-910: reads ``GET {OLLAMA_HOST}/api/tags`` over HTTP, never the ``ollama``
    CLI -- on macOS that binary launches Ollama.app and steals window focus
    whenever the server is unreachable. Matching is an EXACT compare of
    *model_name* against each listed ``name`` (or ``model``), tag included, as
    the ``ollama list`` NAME column was: no ``:latest`` defaulting, no prefix.

    A LISTING, not proof the model can generate. Ollama Cloud kept listing
    ``qwen3.5:cloud`` after retiring it (every call 410 Gone, GH-903/GH-905),
    so a ``:cloud`` tag must never be gated on this alone -- use
    :func:`probe_model_generation`.
    """
    host = resolve_ollama_host()
    if not host_reachable(host):
        return _UNREACHABLE_MSG
    try:
        resp = _get_tags(host, TAGS_CHECK_TIMEOUT_SEC)
        if resp is None:
            return _TIMEOUT_MSG
        if resp.status_code != 200:
            return f"{_UNREACHABLE_MSG} (HTTP {resp.status_code} from /api/tags)"
        names = _listed_model_names(resp)
    except httpx.TimeoutException:
        return _TIMEOUT_MSG
    except (httpx.HTTPError, OSError):
        return _UNREACHABLE_MSG
    except (ValueError, KeyError, TypeError, AttributeError):
        return f"{_UNREACHABLE_MSG} (unreadable /api/tags response)"
    if model_name not in names:
        return f"Ollama model '{model_name}' not found. Pull it with: ollama pull {model_name}"
    return None


#: TCP-connect budget for ``host_reachable``: small and fixed, since an
#: unreachable host does not become reachable by waiting. It only ever
#: short-circuits to unavailable and never proves a model is available.
CONNECT_PROBE_TIMEOUT_SEC = 1.0

#: The ``think`` flag every judge/probe generation sends. A thinking model
#: (e.g. ``qwen3.8:27b``) with ``think`` unset and ``format=json`` puts its
#: answer in ``thinking`` and leaves ``response`` empty, which reads as "no JSON
#: object found" or a timeout rather than a real answer. ``False`` was measured
#: (2026-09-26, GH-903) to return correct JSON in ~8s warm and is harmless on
#: non-thinking models (``qwen3-vl:30b-a3b-instruct``), so it is sent
#: unconditionally rather than per-model. The probe MUST send the same flag as
#: the real page-judge call (``_post_generate``) or a thinking candidate could
#: pass the probe and still fail every judge call. Only the PAGE judge and the
#: probes send it: the table judge ladder and the cell adjudicator use cloud
#: thinking models whose measured accuracy depends on their reasoning traces
#: (see ``table_rung_ollama.py`` and the GH-903 log).
PROBE_THINK = False

#: Wall-clock budget for a generation probe. A cold-loaded model was measured
#: (GH-903, 2026-09-26, unloaded ``qwen3.8:27b`` on the owner's Mac) to take
#: ~46s to answer a 1-token generation; a shorter budget mistook that load for
#: unavailability. Shared by the page-judge probe and the cloud-rung probe.
DEFAULT_PROBE_TIMEOUT_SEC = 120.0

#: Minimal generation: `num_predict=1` bounds the token count so probing a
#: model that turns out to be slow to answer costs one token, not a full
#: judge-sized response.
_PROBE_OPTIONS = {"num_predict": 1}
_PROBE_PROMPT = "hi"


def probe_failure_reason(exc: Exception) -> str:
    """A short, human-readable reason a probe answered "no".

    Only for a DEFINITIVE answer: an HTTP error status (410 retired, 404 never
    pulled) or a refused connection. A timeout is never classified here (it is
    not proof of unavailability); ``probe_model_generation`` reports it from
    ``run_killable``'s own ``TimeoutError`` before this is called.
    """
    if isinstance(exc, httpx.HTTPStatusError):
        body_detail = ""
        try:
            body = exc.response.json()
            if isinstance(body, dict):
                body_detail = str(body.get("error", ""))
        except ValueError:
            body_detail = exc.response.text
        status = exc.response.status_code
        return f"HTTP {status}" + (f": {body_detail}" if body_detail else "")
    return f"{type(exc).__name__}: {exc}"


def host_reachable(host: str, timeout: float = CONNECT_PROBE_TIMEOUT_SEC) -> bool:
    """Cheap "is anything listening at all" check: a raw TCP connect.

    Never spawns a process, sends an HTTP request or generates a token. Not an
    ``httpx`` request on purpose: a peer that trickles the response body defeats
    an httpx timeout, while a bare connect only waits on the TCP handshake. This
    check does not run behind ``run_killable`` (it exists to avoid that spawn).
    Any failure to connect (refused, DNS failure, timeout) means "no daemon
    here", which a caller may treat as definitive.

    A host string that does not parse (a malformed ``OLLAMA_HOST``, e.g. a
    non-numeric port) is also "no daemon here" and degrades, never aborts.
    """
    try:
        parts = urlsplit(host)
        hostname = parts.hostname
        port = parts.port or (443 if parts.scheme == "https" else 80)
    except ValueError:
        return False
    if not hostname:
        return False
    # GH-905 (cubic P2): ``socket.create_connection(..., timeout=)`` bounds each
    # connect, NOT the DNS lookup it performs first, so a slow resolver could
    # block this pre-check past its budget. One TOTAL deadline covers resolve +
    # connect: the lookup runs in a daemon thread joined with the budget (a
    # stuck resolver is abandoned, not waited on, and cannot keep the process
    # alive), and the connect gets only what is left. No process is spawned.
    deadline = time.monotonic() + timeout
    infos = _resolve_within(hostname, port, timeout)
    if not infos:
        return False
    for family, socktype, proto, _canon, sockaddr in infos:
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            return False
        # Socket CONSTRUCTION can fail too (descriptor exhaustion, an address
        # family the host doesn't support); that must degrade to "unreachable",
        # not raise out of routing (GH-905 round 4, cubic P2).
        try:
            sock = socket.socket(family, socktype, proto)
        except OSError:
            continue
        try:
            sock.settimeout(remaining)
            sock.connect(sockaddr)
            return True
        except OSError:
            continue
        finally:
            sock.close()
    return False


def _resolve_within(hostname: str, port: int, timeout: float) -> list[tuple] | None:
    """``getaddrinfo`` bounded by *timeout* seconds; ``None`` on failure or expiry.

    A lookup that outlives *timeout* leaves its daemon thread running until the
    system resolver itself gives up. This is deliberate and bounded: availability
    is resolved once per candidate model per run and then memoized (the judge
    ladder and the pinned cloud rung), so a stuck resolver costs at most a
    handful of short-lived threads per run, never one per page, and a daemon
    thread cannot keep the process alive (GH-905 round 4, cubic P2).
    """

    def _lookup() -> list[tuple] | None:
        try:
            return socket.getaddrinfo(hostname, port, type=socket.SOCK_STREAM)
        except OSError:
            return None

    finished, value = _call_within(_lookup, timeout)
    if not finished or isinstance(value, BaseException):
        return None
    return value  # type: ignore[return-value]


def probe_generate(host: str, model: str, timeout: float) -> dict[str, object]:
    """Top-level, picklable probe body run through ``run_killable``.

    Reached only via ``probe_model_generation``. ``httpx``'s ``timeout=`` is a
    per-read inactivity timeout, so ``run_killable`` is what bounds the call;
    a timeout is therefore re-raised for ``run_killable`` to reclassify.
    Every other failure is returned as a plain dict, not raised: ``run_killable``
    collapses any child exception into a bare ``RuntimeError`` and would lose
    the response body ``probe_failure_reason`` needs.
    """
    try:
        url, extra = ollama_endpoint(host, "/api/generate")
        resp = httpx.post(
            url,
            **extra,
            json={
                "model": model,
                "prompt": _PROBE_PROMPT,
                "stream": False,
                "think": PROBE_THINK,
                "options": _PROBE_OPTIONS,
            },
            timeout=timeout,
        )
        raise_for_status_redacted(resp)
        return {"available": True, "reason": ""}
    except httpx.TimeoutException:
        raise
    except (httpx.HTTPError, OSError) as exc:
        return {"available": False, "reason": probe_failure_reason(exc)}


def probe_model_generation(
    host: str,
    model: str,
    timeout: float,
    *,
    reachable: Callable[[str], bool] | None = None,
    runner: Callable[..., dict] | None = None,
) -> tuple[bool, str]:
    """Whether a real 1-token generation on THIS EXACT *model* succeeds.

    GH-905 (shared with GH-903's page-judge probe). Returns
    ``(available, reason)``; *reason* is "" when available. A listing
    (``ollama list`` / ``/api/tags``) is NOT this check: Ollama Cloud retired
    ``qwen3.5:cloud`` on 2026-09-25 and kept listing it, while every generation
    returned 410 Gone.

    Order: (1) ``host_reachable`` -- a spawn-free TCP connect; unreachable is
    definitive. (2) ``probe_generate`` run through ``run_killable`` with
    *timeout* as the wall-clock deadline, so a peer that trickles bytes cannot
    wedge the caller. A timeout is reported as such (inconclusive, not
    "retired"); an HTTP error status is definitive.

    *reachable* / *runner* default to :func:`host_reachable` /
    :func:`socr.core.killable.run_killable`; callers pass their own module-level
    names so tests that patch those names on the caller keep working.
    """
    from socr.core.killable import CallSpec, run_killable

    reachable = reachable or host_reachable
    runner = runner or run_killable
    if not reachable(host):
        return False, f"ollama host unreachable: {host}"
    spec = CallSpec(
        func="socr.core.ollama_utils:probe_generate",
        args=(host, model, timeout),
    )
    try:
        outcome = runner(spec, timeout=timeout)
    except TimeoutError:
        return False, f"timed out after {timeout:.0f}s"
    if outcome["available"]:
        return True, ""
    return False, str(outcome["reason"])
