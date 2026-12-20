#!/usr/bin/env python3
"""OpenAI-compatible proxy for MiniCPM-V 4.7 35B-A3B via the OpenBMB demo Space.

The Space (openbmb/MiniCPM-V-4.7-Demo) is a Gradio front-end, not an OpenAI
endpoint. This translates Chat Completions requests into a call to its
/predict Gradio API and streams the answer back as OpenAI SSE. Only the
35B-A3B model is served; the 1B name and short aliases route to it. The
Space carries OpenBMB's own demo key, so no key of yours is needed.

    python3 proxy.py --port 8010 --api-key-file .api-key

Standard library only.
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import hmac
import http.client
import ipaddress
import io
import json
import math
import mimetypes
import os
import queue
import random
import re
import select
import signal
import socket
import ssl
import sys
import threading
import time
import traceback
import urllib.error
import urllib.parse
import urllib.request
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

SPACE_URL = "https://openbmb-minicpm-v-4-7-demo.hf.space"
MODEL = "MiniCPM-V-4.7-35B-A3B"
PROXY_VERSION = "1.1.0"
USER_AGENT = f"hf-space-openai-proxy/{PROXY_VERSION}"
_STARTED = time.monotonic()
MAX_UPLOAD_BYTES = 100 * 1024 * 1024
# The Space's app.py clamps max_tokens to this value; larger requests are
# silently reduced upstream, so the proxy advertises the same ceiling.
MAX_OUTPUT_TOKENS = 16384
DEFAULT_MAX_TOKENS = MAX_OUTPUT_TOKENS
MAX_REQUEST_BYTES = 128 * 1024 * 1024
MAX_JSON_BYTES = 1024 * 1024
UPLOAD_CACHE_TTL = 3600.0
UPLOAD_CACHE_MAX = 256
MEDIA_CACHE_TTL = 900.0
MEDIA_CACHE_MAX = 128
MAX_ACTIVE_REQUESTS = 8
# Upstream ModelBest server rejects prompt + requested output beyond this.
CONTEXT_TOKENS = 262144
# Covers estimator error at full scale (observed ~10k tokens at 250k prompt).
CONTEXT_SAFETY_TOKENS = 16384
MIN_OUTPUT_TOKENS = 256
# Rough prompt-token estimate from serialized bytes (no tokenizer in stdlib);
# 3 bytes/token sits between dense token text (~2.9) and prose (~5).
ESTIMATE_BYTES_PER_TOKEN = 3
IMAGE_TOKEN_ESTIMATE = 2048
# Upstream moderation rejects a latest message over ~500 KB; stay below it.
MAX_MESSAGE_BYTES = 450_000
MAX_TOOL_RESULT_BYTES = 200_000
# A client that trickles its request body must not hold a proxy slot (and an
# upstream connection slot) indefinitely; cap the body-read duration.
BODY_READ_TIMEOUT = 30.0
RETRY_ATTEMPTS = 6
RETRYABLE_STATUS = {429, 500, 502, 503, 504}
MAX_HANDLER_THREADS = 32
POOL_ACQUIRE_TIMEOUT = 120.0
MAX_MEDIA_TOTAL_BYTES = MAX_REQUEST_BYTES
MAX_MEDIA_SECONDS = 600.0
MEDIA_FETCH_TIMEOUT = 120.0
MAX_SSE_LINE_BYTES = 1024 * 1024
MAX_SSE_EVENT_BYTES = 2 * 1024 * 1024
SLOT_UNIT_BYTES = 16 * 1024 * 1024
SHUTDOWN_DRAIN_SECONDS = 30.0
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tiff", ".webp", ".gif"}
VIDEO_EXTENSIONS = {".mp4", ".mkv", ".mov", ".avi", ".flv", ".wmv", ".webm", ".m4v"}
MIME_EXTENSIONS = {"video/x-matroska": ".mkv", "image/jpg": ".jpg", "image/pjpeg": ".jpg"}

CONFIG = {
    "space": SPACE_URL,
    "timeout": 660.0,
    "api_key": None,
    "default_max_tokens": DEFAULT_MAX_TOKENS,
    "cors_origin": None,
}

_UPLOAD_CACHE: dict[str, tuple[float, dict]] = {}
_MEDIA_CACHE: dict[str, tuple[float, dict]] = {}
_CACHE_LOCK = threading.Lock()
_CACHE_GENERATION = 0
_MEDIA_INFLIGHT: dict[str, threading.Event] = {}
_PAYLOAD_STATS = threading.local()
_MEDIA_BUDGET = threading.local()
_ACTIVE_LOCK = threading.Lock()
_ACTIVE_REQUESTS = 0


class WeightedSemaphore:
    """Token-bucket semaphore; large requests cost more than one slot."""

    def __init__(self, capacity: int) -> None:
        self._capacity = capacity
        self._used = 0
        self._cond = threading.Condition()

    def _cost(self, cost: int) -> int:
        return max(1, min(cost, self._capacity))

    def acquire(self, cost: int = 1) -> bool:
        cost = self._cost(cost)
        with self._cond:
            if self._used + cost > self._capacity:
                return False
            self._used += cost
            return True

    def release(self, cost: int = 1) -> None:
        with self._cond:
            self._used = max(0, self._used - self._cost(cost))
            self._cond.notify_all()


_REQUEST_SLOTS = WeightedSemaphore(MAX_ACTIVE_REQUESTS)


def _active_add(delta: int) -> int:
    global _ACTIVE_REQUESTS
    with _ACTIVE_LOCK:
        _ACTIVE_REQUESTS += delta
        return _ACTIVE_REQUESTS

# Keep-alive pool: one HTTPSConnection per Space, reused across requests and
# across the predict -> SSE pair. Opening a fresh TLS connection to the Space
# costs ~0.6 s; the demo Space honors keep-alive and sends EOF after the final
# SSE event, so a fully drained connection can be returned to the pool.
POOL_SIZE = 4
POOL_IDLE_TIMEOUT = 60.0
_POOL_LOCK = threading.RLock()
_POOLS: dict[str, "ConnectionPool"] = {}
_SSL_CONTEXT = ssl.create_default_context()


class ConnectionPool:
    """A small pool of keep-alive HTTPS connections to one Space host."""

    def __init__(self, base: str, timeout: float) -> None:
        parsed = urllib.parse.urlsplit(base)
        self._host = parsed.hostname
        self._port = parsed.port or (443 if parsed.scheme == "https" else 80)
        self._https = parsed.scheme == "https"
        self._timeout = timeout
        self._idle: "queue.Queue[http.client.HTTPSConnection]" = queue.Queue()
        self._created = 0
        self._cond = threading.Condition(_POOL_LOCK)

    def _connect(self) -> http.client.HTTPSConnection:
        if self._https:
            conn = http.client.HTTPSConnection(self._host, self._port, timeout=self._timeout,
                                               context=_SSL_CONTEXT)
        else:
            conn = http.client.HTTPConnection(self._host, self._port, timeout=self._timeout)
        conn._used = time.monotonic()
        conn._connected = False  # becomes True on first actual use
        with self._cond:
            self._created += 1
        return conn

    def _prune(self) -> None:
        # Drop idle connections that were not used within the idle timeout,
        # or that the server already closed while idle (EOF).
        now = time.monotonic()
        rest: list = []
        while not self._idle.empty():
            conn = self._idle.get_nowait()
            stale = now - conn._used >= POOL_IDLE_TIMEOUT
            if not stale and conn.sock is not None:
                # Non-blocking liveness probe: if the server closed the
                # connection while it sat idle, the socket is readable and
                # yields EOF. A live idle socket is not readable.
                try:
                    if conn.sock.fileno() < 0:
                        stale = True
                    else:
                        readable, _, _ = select.select([conn.sock], [], [], 0)
                        if readable and conn.sock.recv(1, socket.MSG_PEEK) == b"":
                            stale = True
                except (BlockingIOError, InterruptedError, OSError, ValueError):
                    stale = True
            elif conn.sock is None and conn._connected:
                # A connection that was connected before but whose socket is
                # now gone was torn down (server close or reset). Brand-new
                # lazy connections have sock=None too; those must be kept.
                stale = True
            if not stale:
                rest.append(conn)
            else:
                try:
                    conn.close()
                except Exception:
                    pass
                with self._cond:
                    self._created -= 1
        for conn in rest:
            self._idle.put_nowait(conn)
        if rest:
            self._cond.notify_all()

    def snapshot(self) -> dict:
        with self._cond:
            return {"created": self._created, "idle": self._idle.qsize()}

    def acquire(self, timeout: float = POOL_ACQUIRE_TIMEOUT) -> http.client.HTTPSConnection:
        deadline = time.monotonic() + timeout
        with self._cond:
            self._prune()
            while True:
                try:
                    return self._idle.get_nowait()
                except queue.Empty:
                    pass
                # No idle slot; open one new connection. Cap total connections
                # so a burst of requests cannot open unbounded sockets.
                if self._created < POOL_SIZE:
                    return self._connect()
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise TimeoutError("timed out waiting for a pooled Space connection")
                # Predicate checks happen under the lock, so a release cannot
                # slip between the empty check and the wait (lost wakeup).
                self._cond.wait(timeout=min(5.0, remaining))
                self._prune()

    def release(self, conn: http.client.HTTPSConnection) -> None:
        conn._used = time.monotonic()
        conn._connected = True
        with self._cond:
            self._idle.put_nowait(conn)
            self._cond.notify()

    def discard(self, conn: http.client.HTTPSConnection) -> None:
        """Drop a dead connection and free its pool slot so a replacement can
        be created on the next acquire."""
        try:
            conn.close()
        except Exception:
            pass
        with self._cond:
            self._created = max(0, self._created - 1)
            self._cond.notify()

    def close_all(self) -> None:
        drained = []
        with self._cond:
            while not self._idle.empty():
                drained.append(self._idle.get_nowait())
            # Only idle connections are closed; checked-out ones keep their
            # accounting until release/discard, and waiters are woken.
            self._created = max(0, self._created - len(drained))
            self._cond.notify_all()
        for conn in drained:
            try:
                conn.close()
            except Exception:
                pass


def _pool_for(base: str) -> ConnectionPool:
    with _POOL_LOCK:
        pool = _POOLS.get(base)
        if pool is None:
            pool = ConnectionPool(base, CONFIG["timeout"])
            _POOLS[base] = pool
        return pool


def clear_stale_uploads(message: str) -> bool:
    """A Space restart invalidates uploaded paths; re-upload on the next try."""
    lowered = message.lower()
    if any(p in lowered for p in ("file is unavailable", "upload it again",
                                   "no such file", "file not found")):
        global _CACHE_GENERATION
        with _CACHE_LOCK:
            _UPLOAD_CACHE.clear()
            _MEDIA_CACHE.clear()
            _CACHE_GENERATION += 1
        sys.stderr.write("[proxy] cleared upload/media caches (stale Space files)\n")
        return True
    return False


def space_api(path: str) -> str:
    return f"{CONFIG['space'].rstrip('/')}/gradio_api{path}"


def _http_json(url: str, payload: dict | None = None, sent_state: list | None = None,
               payload_bytes: bytes | None = None) -> Any:
    """POST JSON to a gradio_api URL over a pooled keep-alive connection."""
    data = payload_bytes if payload_bytes is not None else (
        json.dumps(payload).encode() if payload is not None else None)
    pool = _pool_for(CONFIG["space"])
    conn = pool.acquire()
    try:
        if sent_state is not None:
            sent_state[0] = True
        conn.request("POST", url, body=data, headers={
            "Content-Type": "application/json",
            "User-Agent": USER_AGENT,
            "Accept": "application/json",
        })
        resp = conn.getresponse()
        raw = resp.read(MAX_JSON_BYTES + 1)
        if len(raw) > MAX_JSON_BYTES:
            raise RuntimeError("Space response is too large")
        if not 200 <= resp.status < 300:
            # Surface a urllib-style error so the existing retry/error mapping
            # handles status codes exactly as before. The connection is still
            # drained and therefore reusable.
            detail = raw.decode(errors="replace")
            raise urllib.error.HTTPError(url, resp.status, detail[:2000], resp.headers,
                                         io.BytesIO(detail.encode()))
        try:
            parsed = json.loads(raw.decode())
        except ValueError as exc:
            raise RuntimeError(f"Space returned invalid JSON: {exc}") from exc
    except urllib.error.HTTPError:
        pool.release(conn)
        raise
    except Exception:
        # An I/O error usually means the connection is dead; discard it
        # so its pool slot is freed for a fresh replacement.
        pool.discard(conn)
        raise
    pool.release(conn)
    return parsed


def _copy_file_data(file_data: dict) -> dict:
    copied = dict(file_data)
    if isinstance(copied.get("meta"), dict):
        copied["meta"] = dict(copied["meta"])
    return copied


def upload_bytes(data: bytes, filename: str, mime: str, digest: str | None = None) -> dict:
    """Upload one file to the Space and return a Gradio FileData dict."""
    digest = digest or hashlib.sha256(data).hexdigest()
    safe_name = re.sub(r"[^A-Za-z0-9._-]+", "_", filename) or "upload"
    cache_key = f"{digest}:{mime}:{Path(safe_name).suffix.lower()}"
    now = time.monotonic()
    with _CACHE_LOCK:
        generation = _CACHE_GENERATION
        cached = _UPLOAD_CACHE.get(cache_key)
        if cached and now - cached[0] < UPLOAD_CACHE_TTL:
            # Refresh recency without extending the TTL.
            _UPLOAD_CACHE[cache_key] = _UPLOAD_CACHE.pop(cache_key)
            return _copy_file_data(cached[1])
        if cached:
            _UPLOAD_CACHE.pop(cache_key, None)

    boundary = "----proxy" + uuid.uuid4().hex
    head = (
        f"--{boundary}\r\n"
        f'Content-Disposition: form-data; name="files"; filename="{safe_name}"\r\n'
        f"Content-Type: {mime}\r\n\r\n"
    ).encode()
    tail = f"\r\n--{boundary}--\r\n".encode()
    sent = [False]

    url = space_api("/upload?upload_id=" + uuid.uuid4().hex)
    pool = _pool_for(CONFIG["space"])

    def upload_once() -> Any:
        conn = pool.acquire()
        try:
            sent[0] = True
            # Staged send: avoids concatenating a second full copy of the file.
            conn.putrequest("POST", url)
            conn.putheader("Content-Type", f"multipart/form-data; boundary={boundary}")
            conn.putheader("Content-Length", str(len(head) + len(data) + len(tail)))
            conn.putheader("User-Agent", USER_AGENT)
            conn.endheaders()
            conn.send(head)
            conn.send(data)
            conn.send(tail)
            resp = conn.getresponse()
            raw = resp.read(MAX_JSON_BYTES + 1)
            if len(raw) > MAX_JSON_BYTES:
                raise RuntimeError("Space upload response is too large")
            if not 200 <= resp.status < 300:
                detail = raw.decode(errors="replace")
                raise urllib.error.HTTPError(url, resp.status, detail[:2000], resp.headers,
                                             io.BytesIO(detail.encode()))
            try:
                result = json.loads(raw.decode())
            except ValueError as exc:
                raise RuntimeError(f"Space upload returned invalid JSON: {exc}") from exc
        except urllib.error.HTTPError:
            pool.release(conn)
            raise
        except Exception:
            pool.discard(conn)
            raise
        pool.release(conn)
        return result

    try:
        paths = _retrying(upload_once, sent_flag=sent)
    except ValueError as exc:
        raise RuntimeError(f"Space upload returned invalid JSON: {exc}") from exc

    if not paths or not isinstance(paths, list):
        raise RuntimeError("Space upload returned no path")
    file_data = {
        "path": paths[0],
        "url": None,
        "size": len(data),
        "orig_name": safe_name,
        "mime_type": mime,
        "is_stream": False,
        "meta": {"_type": "gradio.FileData"},
    }
    with _CACHE_LOCK:
        # A clear during the upload (Space restart) means this path may
        # already be dead; return it for this request but do not cache it.
        if generation == _CACHE_GENERATION:
            now = time.monotonic()
            expired = [key for key, (stamp, _) in _UPLOAD_CACHE.items() if now - stamp >= UPLOAD_CACHE_TTL]
            for key in expired:
                _UPLOAD_CACHE.pop(key, None)
            while len(_UPLOAD_CACHE) >= UPLOAD_CACHE_MAX:
                _UPLOAD_CACHE.pop(next(iter(_UPLOAD_CACHE)))
            _UPLOAD_CACHE[cache_key] = (now, file_data)
    return _copy_file_data(file_data)


def media_extension(mime: str, name: str = "") -> str:
    """Pick the suffix the Space's upload validator will recognize."""
    ext = mimetypes.guess_extension(mime) or MIME_EXTENSIONS.get(mime, "")
    if ext in ("", ".bin"):
        suffix = Path(name).suffix.lower()
        if suffix in IMAGE_EXTENSIONS or suffix in VIDEO_EXTENSIONS:
            ext = suffix
        else:
            ext = MIME_EXTENSIONS.get(mime, "")
    return ".jpg" if ext == ".jpe" else (ext or ".bin")


class MediaFetchError(RuntimeError):
    """The media origin failed transiently (502), unlike a bad client URL (400)."""


def _embedded_ipv4(address: ipaddress.IPv6Address) -> ipaddress.IPv4Address | None:
    value = int(address)
    if address in ipaddress.IPv6Network("64:ff9b::/96"):  # NAT64 well-known prefix
        return ipaddress.IPv4Address(value & 0xFFFFFFFF)
    if address in ipaddress.IPv6Network("2002::/16"):  # 6to4 embeds IPv4 in bits 16-48
        return ipaddress.IPv4Address((value >> 80) & 0xFFFFFFFF)
    return None


def validate_media_url(url: str) -> str:
    """Reject media URLs that point at non-public addresses (SSRF guard).

    Returns the first validated IP; the fetch connects to that address
    (pinned), so a DNS-rebinding answer afterwards cannot redirect the
    connection elsewhere. Redirects are revalidated and re-pinned.
    """
    parsed = urllib.parse.urlsplit(url)
    if parsed.scheme not in ("http", "https"):
        raise ValueError("Media URL must use http or https")
    if not parsed.hostname:
        raise ValueError("Media URL must include a host")
    if parsed.username or parsed.password:
        raise ValueError("Media URL must not include credentials")
    try:
        port = parsed.port or (443 if parsed.scheme == "https" else 80)
    except ValueError as exc:
        raise ValueError("Media URL has an invalid port") from exc
    if port not in (80, 443):
        raise ValueError("Media URL must use port 80 or 443")
    try:
        infos = socket.getaddrinfo(parsed.hostname, port, type=socket.SOCK_STREAM)
    except socket.gaierror as exc:
        raise ValueError(f"Cannot resolve media URL host: {parsed.hostname}") from exc
    if not infos:
        raise ValueError(f"Cannot resolve media URL host: {parsed.hostname}")
    for info in infos:
        try:
            address = ipaddress.ip_address(info[4][0])
        except ValueError as exc:
            raise ValueError("Media URL resolved to an invalid address") from exc
        if not address.is_global:
            raise ValueError("Media URL must resolve to a public IP address")
        embedded = _embedded_ipv4(address) if isinstance(address, ipaddress.IPv6Address) else None
        if embedded is not None and not embedded.is_global:
            raise ValueError("Media URL must resolve to a public IP address")
    return infos[0][4][0]


def _pinned_media_opener(first_url: str, first_ip: str):
    """Opener whose connections dial the validated IP, not a fresh DNS answer.

    Direct connections only: an environment HTTP proxy could bypass the
    address checks by connecting to a private target on our behalf. TLS
    still verifies the original hostname (SNI and certificate).
    """
    pins: dict[str, str] = {}
    first_host = urllib.parse.urlsplit(first_url).hostname
    if first_host:
        pins[first_host.lower()] = first_ip

    def _ip_for(host: str) -> str:
        return pins.get((host or "").lower(), host)

    class _PinnedHTTP(http.client.HTTPConnection):
        def connect(self):  # type: ignore[override]
            self.sock = socket.create_connection(
                (_ip_for(self.host), self.port), self.timeout, self.source_address)
            if self._tunnel_host:
                self._tunnel()

    class _PinnedHTTPS(http.client.HTTPSConnection):
        def connect(self):  # type: ignore[override]
            _PinnedHTTP.connect(self)
            server_hostname = self._tunnel_host or self.host
            self.sock = self._context.wrap_socket(self.sock, server_hostname=server_hostname)

    class _Redirect(urllib.request.HTTPRedirectHandler):
        def redirect_request(self, req, fp, code, msg, headers, newurl):
            ip = validate_media_url(newurl)
            host = urllib.parse.urlsplit(newurl).hostname
            if host:
                pins[host.lower()] = ip
            return super().redirect_request(req, fp, code, msg, headers, newurl)

    class _HTTPHandler(urllib.request.HTTPHandler):
        def http_open(self, req):
            return self.do_open(_PinnedHTTP, req)

    class _HTTPSHandler(urllib.request.HTTPSHandler):
        def http_open(self, req):
            return self.do_open(_PinnedHTTPS, req)

    return urllib.request.build_opener(
        urllib.request.ProxyHandler({}), _Redirect(), _HTTPHandler(), _HTTPSHandler())


def load_media(url: str) -> tuple[bytes, str, str, str]:
    """Return (bytes, filename, mime, sha256 digest) for a data: or http(s) URL."""
    if url.startswith("data:"):
        match = re.match(r"data:([^;,]*)(;base64)?,(.*)", url, re.S)
        if not match:
            raise ValueError("Invalid data URL")
        mime = (match.group(1) or "application/octet-stream").split(";")[0].strip().lower()
        if not re.fullmatch(r"[\w.+-]+/[\w.+-]+", mime):
            raise ValueError("Invalid media type in data URL")
        raw = match.group(3)
        data = base64.b64decode(raw) if match.group(2) else urllib.parse.unquote_to_bytes(raw)
        if len(data) > MAX_UPLOAD_BYTES:
            raise ValueError("Media file is larger than 100 MB")
        ext = media_extension(mime)
        digest = hashlib.sha256(data).hexdigest()
        return data, f"upload-{digest[:12]}{ext}", mime, digest

    path = urllib.parse.urlparse(url).path
    name = urllib.parse.unquote(path.rsplit("/", 1)[-1])
    guessed = mimetypes.guess_type(name)[0] or ""

    def fetch_once() -> tuple[bytes, str]:
        first_ip = validate_media_url(url)
        opener = _pinned_media_opener(url, first_ip)
        req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
        deadline = min(time.monotonic() + MEDIA_FETCH_TIMEOUT,
                       getattr(_MEDIA_BUDGET, "deadline", float("inf")))
        with opener.open(req, timeout=MEDIA_FETCH_TIMEOUT) as resp:
            length = resp.headers.get("Content-Length")
            try:
                declared = int(length) if length else 0
            except ValueError:
                declared = 0
            if declared > MAX_UPLOAD_BYTES:
                raise ValueError("Media file is larger than 100 MB")
            mime = (resp.headers.get("Content-Type") or "").split(";")[0].strip().lower()
            if not re.fullmatch(r"[\w.+-]+/[\w.+-]+", mime):
                mime = ""
            if (mime and not mime.startswith(("image/", "video/"))
                    and mime != "application/octet-stream"
                    and not guessed.startswith(("image/", "video/"))):
                raise ValueError(f"Unsupported media type: {mime}")
            chunks: list[bytes] = []
            total = 0
            while True:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise TimeoutError("media download timed out")
                try:
                    sock = resp.fp.raw._sock  # best effort: tighten per-recv timeout
                    sock.settimeout(remaining)
                except Exception:
                    pass
                chunk = resp.read(65536)
                if not chunk:
                    break
                total += len(chunk)
                if total > MAX_UPLOAD_BYTES:
                    raise ValueError("Media file is larger than 100 MB")
                chunks.append(chunk)
            return b"".join(chunks), mime

    try:
        data, mime = _retrying(fetch_once, attempts=3)
    except urllib.error.HTTPError as exc:
        if exc.code == 429 or exc.code >= 500:
            raise MediaFetchError(f"Media URL returned HTTP {exc.code}") from exc
        raise ValueError(f"Media URL returned HTTP {exc.code}") from exc
    except (urllib.error.URLError, TimeoutError, ConnectionError, http.client.HTTPException) as exc:
        raise MediaFetchError("Could not fetch media URL") from exc
    if not mime or not (mime.startswith("image/") or mime.startswith("video/")):
        if guessed.startswith(("image/", "video/")):
            mime = guessed
    if not mime:
        mime = "application/octet-stream"
    ext = media_extension(mime, name)
    digest = hashlib.sha256(data).hexdigest()
    filename = f"upload-{digest[:12]}{ext}"
    return data, filename, mime, digest


def _check_media_magic(data: bytes, mime: str) -> None:
    """Reject bytes that do not match the declared common media type."""
    kind = {"image/jpg": "image/jpeg", "image/x-png": "image/png"}.get(mime, mime)
    ok: bool | None = None
    if kind == "image/png":
        ok = data.startswith(b"\x89PNG\r\n\x1a\n")
    elif kind == "image/jpeg":
        ok = data.startswith(b"\xff\xd8\xff")
    elif kind == "image/gif":
        ok = data.startswith((b"GIF87a", b"GIF89a"))
    elif kind == "image/webp":
        ok = len(data) >= 12 and data[:4] == b"RIFF" and data[8:12] == b"WEBP"
    elif kind == "image/bmp":
        ok = data.startswith(b"BM")
    elif kind == "image/tiff":
        ok = data.startswith((b"II*\x00", b"MM\x00*"))
    elif kind == "image/svg+xml":
        head = data[:512].decode("utf-8", errors="ignore").lower()
        ok = "<svg" in head
    elif kind in ("video/mp4", "video/quicktime", "video/x-m4v", "video/mp4v-es"):
        ok = len(data) >= 12 and data[4:8] == b"ftyp"
    elif kind in ("video/webm", "video/x-matroska"):
        ok = data.startswith(b"\x1aE\xdf\xa3")
    elif kind == "video/x-msvideo":
        ok = len(data) >= 12 and data[:4] == b"RIFF" and data[8:12] == b"AVI "
    elif kind == "video/x-flv":
        ok = data.startswith(b"FLV")
    elif kind == "video/x-ms-wmv":
        ok = data[:16] == bytes.fromhex("3026b2758e66cf11a6d8a2c92c1f6a7")
    if ok is False:
        raise ValueError(f"Media content does not match declared type: {mime}")


def media_to_file(url: str) -> dict:
    # Cache the finished FileData, not just the upload: a long history must
    # not re-download the same URL (or fail if the URL's signature expired).
    # Concurrent requests for the same URL share one fetch via _MEDIA_INFLIGHT.
    key = hashlib.sha256(url.encode("utf-8", "surrogatepass")).hexdigest()
    while True:
        with _CACHE_LOCK:
            generation = _CACHE_GENERATION
            now = time.monotonic()
            cached = _MEDIA_CACHE.get(key)
            if cached and now - cached[0] < MEDIA_CACHE_TTL:
                _MEDIA_CACHE[key] = _MEDIA_CACHE.pop(key)  # refresh recency, keep TTL stamp
                return _copy_file_data(cached[1])
            if cached:
                _MEDIA_CACHE.pop(key, None)
            event = _MEDIA_INFLIGHT.get(key)
            if event is None:
                event = threading.Event()
                _MEDIA_INFLIGHT[key] = event
                break
        event.wait()

    try:
        data, filename, mime, digest = load_media(url)
        if not (mime.startswith("image/") or mime.startswith("video/")):
            raise ValueError(f"Unsupported media type: {mime}")
        _check_media_magic(data, mime)
        spent = getattr(_MEDIA_BUDGET, "bytes", 0)
        if spent + len(data) > MAX_MEDIA_TOTAL_BYTES:
            raise ValueError("Media in one request exceeds 128 MB in total")
        _MEDIA_BUDGET.bytes = spent + len(data)
        file_data = upload_bytes(data, filename, mime, digest)
    finally:
        with _CACHE_LOCK:
            _MEDIA_INFLIGHT.pop(key, None)
        event.set()

    with _CACHE_LOCK:
        if generation == _CACHE_GENERATION:
            now = time.monotonic()
            expired = [k for k, (stamp, _) in _MEDIA_CACHE.items() if now - stamp >= MEDIA_CACHE_TTL]
            for k in expired:
                _MEDIA_CACHE.pop(k, None)
            while len(_MEDIA_CACHE) >= MEDIA_CACHE_MAX:
                _MEDIA_CACHE.pop(next(iter(_MEDIA_CACHE)))
            _MEDIA_CACHE[key] = (now, file_data)
    return _copy_file_data(file_data)


def text_of(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "".join(
            str(part.get("text") or "")
            for part in content
            if isinstance(part, dict) and part.get("type") in ("text", "input_text")
        )
    return ""


def parse_content(content: Any) -> tuple[str, list[dict]]:
    """Split OpenAI message content into text + uploaded Gradio FileData."""
    if isinstance(content, str):
        return content, []
    if not isinstance(content, list):
        return "", []

    texts: list[str] = []
    files: list[dict] = []
    for part in content:
        if not isinstance(part, dict):
            continue
        kind = part.get("type")
        if kind in ("text", "input_text"):
            texts.append(str(part.get("text") or ""))
        elif kind in ("image_url", "input_image", "image"):
            image = part.get("image_url") or part.get("image") or part.get("url") or {}
            url = image.get("url") if isinstance(image, dict) else image
            if not isinstance(url, str) or not url:
                raise ValueError("image_url part is missing a URL")
            files.append(media_to_file(url))
        elif kind == "video_url":
            video = part.get("video_url") or part.get("url") or {}
            url = video.get("url") if isinstance(video, dict) else video
            if not isinstance(url, str) or not url:
                raise ValueError("video_url part is missing a URL")
            files.append(media_to_file(url))
        else:
            raise ValueError(f"Unsupported content part type: {kind}")
    return "\n".join(t for t in texts if t), files


def count_media_parts(messages: list[dict]) -> tuple[int, int]:
    """Count (media, videos) in user messages before any file is uploaded."""
    media = 0
    videos = 0
    for msg in messages:
        if msg.get("role") != "user":
            continue
        content = msg.get("content")
        if not isinstance(content, list):
            continue
        for part in content:
            if not isinstance(part, dict):
                continue
            if part.get("type") == "video_url":
                media += 1
                videos += 1
            elif part.get("type") in ("image_url", "input_image", "image"):
                media += 1
    return media, videos


def _truncate_middle(text: str, limit: int = MAX_TOOL_RESULT_BYTES) -> str:
    raw = text.encode()
    if len(raw) <= limit:
        return text
    marker = f"\n[proxy: omitted middle of oversized tool result ({len(raw)} bytes)]\n".encode()
    head_n = max(0, (limit - len(marker)) // 2)
    tail_n = max(0, limit - len(marker) - head_n)
    head = raw[:head_n].decode(errors="ignore")
    tail = raw[len(raw) - tail_n:].decode(errors="ignore") if tail_n else ""
    return head + marker.decode() + tail


def _tool_content(value: Any) -> str:
    if isinstance(value, str):
        result = value
    elif isinstance(value, list) and text_of(value):
        result = text_of(value)
    elif value is None:
        result = ""
    else:
        result = json.dumps(value, ensure_ascii=False)
    return _truncate_middle(result)


MISSING_TOOL_RESULT = "[tool result omitted: missing from client history]"


def sanitize_tool_events(events: list[dict], fill_missing: bool = False) -> list[dict]:
    """Keep only complete assistant-tool_call/tool_result blocks.

    The Space validates tool history strictly: every call needs a matching
    result and results cannot appear without their call. With fill_missing
    (history turns), a call whose result the client dropped (pruning or
    compaction) gets a placeholder instead of losing the whole block.
    """
    cleaned: list[dict] = []
    index = 0
    while index < len(events):
        event = events[index]
        if event.get("role") == "assistant" and event.get("tool_calls"):
            calls = []
            seen_ids: set[str] = set()
            for call in event["tool_calls"]:
                if not isinstance(call, dict) or call.get("type") != "function":
                    continue
                function = call.get("function") or {}
                call_id = call.get("id")
                name = function.get("name")
                arguments = function.get("arguments")
                if (not isinstance(call_id, str) or not call_id or call_id in seen_ids
                        or not isinstance(name, str) or not name):
                    continue
                if not isinstance(arguments, str):
                    arguments = json.dumps(arguments or {}, ensure_ascii=False)
                seen_ids.add(call_id)
                calls.append({
                    "id": call_id,
                    "type": "function",
                    "function": {"name": name, "arguments": arguments},
                })
            if not calls:
                index += 1
                continue

            call_ids = {call["id"] for call in calls}
            results: dict[str, dict] = {}
            cursor = index + 1
            while cursor < len(events) and events[cursor].get("role") == "tool":
                tool_event = events[cursor]
                call_id = tool_event.get("tool_call_id")
                if call_id in call_ids and call_id not in results:
                    results[call_id] = {
                        "role": "tool",
                        "tool_call_id": call_id,
                        "content": _tool_content(tool_event.get("content")),
                    }
                cursor += 1

            if len(results) == len(calls) or fill_missing:
                cleaned.append({
                    "role": "assistant",
                    "content": event.get("content") or None,
                    "tool_calls": calls,
                })
                for call in calls:
                    cleaned.append(results.get(call["id"]) or {
                        "role": "tool",
                        "tool_call_id": call["id"],
                        "content": MISSING_TOOL_RESULT,
                    })
            index = cursor
        else:
            # Orphan tool results are dropped.
            if event.get("role") != "tool":
                cleaned.append(event)
            index += 1
    return cleaned


def conversation(messages: list[dict]) -> tuple[list, str, list[dict], str, list[dict]]:
    """Convert OpenAI messages to (history, message, files, system_text, tools)."""
    system_parts: list[str] = []
    turns: list[dict] = []

    def new_turn(text: str = "", files: list[dict] | None = None) -> dict:
        turn = {"user": text, "assistant": "", "files": files or [], "tools": []}
        turns.append(turn)
        return turn

    for msg in messages:
        role = msg.get("role")
        if role in ("system", "developer"):
            system_parts.append(text_of(msg.get("content")))
        elif role == "user":
            text, files = parse_content(msg.get("content"))
            new_turn(text, files)
        elif role == "assistant":
            # Never fetch media from assistant history: only the text matters,
            # and an uploaded image in a past answer must not be re-sent.
            text = text_of(msg.get("content"))
            turn = turns[-1] if turns else new_turn()
            if msg.get("tool_calls"):
                turn["tools"].append({
                    "role": "assistant",
                    "content": text or None,
                    "tool_calls": msg["tool_calls"],
                })
            elif text:
                # With tool_calls the text already lives on the tool-call
                # event; storing it twice would duplicate it in the Space.
                # Consecutive plain assistant messages must not overwrite.
                turn["assistant"] = f"{turn['assistant']}\n\n{text}" if turn["assistant"] else text
        elif role == "tool":
            turn = turns[-1] if turns else new_turn()
            turn["tools"].append({
                "role": "tool",
                "tool_call_id": msg.get("tool_call_id"),
                "content": msg.get("content"),
            })
        else:
            raise ValueError(f"Unsupported message role: {role}")

    if turns and not turns[-1]["assistant"]:
        current = turns.pop()
    else:
        current = {"user": "", "assistant": "", "files": [], "tools": []}

    # History blocks keep their calls with placeholder results; the trailing
    # turn keeps the stricter drop-incomplete rule.
    for turn in turns:
        turn["tools"] = sanitize_tool_events(turn["tools"], fill_missing=True)
    current["tools"] = sanitize_tool_events(current["tools"])

    system_text = "\n\n".join(p for p in system_parts if p)
    if system_text:
        # The Space has no system role: attach instructions to the first user turn.
        if turns:
            turns[0]["user"] = f"{system_text}\n\n{turns[0]['user']}".strip()
        else:
            current["user"] = f"{system_text}\n\n{current['user']}".strip()

    history = []
    for turn in turns:
        if turn["user"] or turn["files"] or turn["assistant"] or turn["tools"]:
            row = [turn["user"], turn["assistant"], turn["files"]]
            if turn["tools"]:
                row.append(turn["tools"])
            history.append(row)
    return history, current["user"], current["files"], system_text, current["tools"]


def normalize_model(name: Any) -> str:
    """Map any accepted name to the single served model, else raise.

    1B names route to 35B-A3B because this proxy only serves that model.
    """
    short = str(name).rsplit("/", 1)[-1].lower() if name else ""
    if short in ("", MODEL.lower(), "minicpm-v", "minicpm-v-4.7",
                 "minicpm-v-4.7-demo", "minicpm-v-4.7-35b",
                 "minicpm-v-4.7-35b-a3b", "minicpm-v-4.7-1b"):
        return MODEL
    raise ValueError(f"Unknown model '{name}'. Available: {MODEL}")


def normalize_tool_choice(choice: Any) -> str:
    if isinstance(choice, dict):
        function = choice.get("function")
        name = function.get("name") if isinstance(function, dict) else None
        if choice.get("type") == "function" and name:
            return f"function:{name}"
        return "auto"
    return choice if choice in ("auto", "required", "none") else "auto"


def normalize_tools(raw_tools: Any, raw_choice: Any) -> tuple[list[dict] | None, str]:
    """Drop tool schemas the Space rejects (invalid/duplicate names, bad schemas)."""
    tools: list[dict] = []
    seen: set[str] = set()
    for tool in raw_tools if isinstance(raw_tools, list) else []:
        if not isinstance(tool, dict) or tool.get("type") != "function":
            continue
        function = tool.get("function") or {}
        if not isinstance(function, dict):
            continue
        name = function.get("name")
        parameters = function.get("parameters")
        if parameters is None:
            # OpenAI makes `parameters` optional; the Space fills in {} too.
            parameters = {}
        if not isinstance(name, str) or not re.fullmatch(r"[A-Za-z0-9_-]{1,64}", name):
            continue
        if name in seen or not isinstance(parameters, dict):
            continue
        seen.add(name)
        clean = {"name": name, "parameters": parameters}
        if isinstance(function.get("description"), str) and function["description"]:
            clean["description"] = function["description"]
        tools.append({"type": "function", "function": clean})

    if not tools:
        return None, "auto"

    tool_choice = normalize_tool_choice(raw_choice)
    if tool_choice.startswith("function:") and tool_choice[9:] not in seen:
        tool_choice = "auto"
    return tools, tool_choice


def _split_message_bytes(text: str) -> list[str]:
    """Split on UTF-8 byte boundaries so no chunk exceeds MAX_MESSAGE_BYTES."""
    raw = text.encode()
    if len(raw) <= MAX_MESSAGE_BYTES:
        return [text]
    chunks: list[str] = []
    start = 0
    while start < len(raw):
        end = min(len(raw), start + MAX_MESSAGE_BYTES)
        while end < len(raw) and end > start and (raw[end] & 0xC0) == 0x80:
            end -= 1
        chunks.append(raw[start:end].decode())
        start = end
    return chunks


def payload_stats(data: list) -> tuple[int, int]:
    """(serialized bytes, estimated prompt tokens) for one /predict payload."""
    raw = json.dumps(data, ensure_ascii=False).encode()
    files = 0
    if len(data) > 2 and isinstance(data[2], list):
        files += len(data[2])
    if len(data) > 1 and isinstance(data[1], list):
        for turn in data[1]:
            if isinstance(turn, (list, tuple)) and len(turn) > 2 and isinstance(turn[2], list):
                files += len(turn[2])
    return len(raw), len(raw) // ESTIMATE_BYTES_PER_TOKEN + files * IMAGE_TOKEN_ESTIMATE


def build_payload(body: dict) -> list:
    """OpenAI request body -> the Space's 18-element /predict data list."""
    messages = body.get("messages")
    if not isinstance(messages, list) or not messages:
        raise ValueError("messages must be a non-empty array")
    if any(not isinstance(message, dict) for message in messages):
        raise ValueError("each message must be an object")
    normalize_model(body.get("model"))  # validate; raises on unknown names
    if body.get("n") not in (None, 1):
        raise ValueError("Only n=1 is supported")
    response_format = body.get("response_format")
    if response_format is not None:
        if not isinstance(response_format, dict) or response_format.get("type") not in (None, "text"):
            raise ValueError("Only response_format {'type': 'text'} is supported")
    # Validate media shape before conversation() downloads and uploads files.
    media_count, video_count = count_media_parts(messages)
    if media_count > 64:
        raise ValueError("A conversation can contain at most 64 media files")
    if video_count > 1:
        raise ValueError("Only one video is supported per request")
    if video_count and media_count != video_count:
        raise ValueError("Images and video cannot be mixed in one request")
    _MEDIA_BUDGET.bytes = 0
    _MEDIA_BUDGET.deadline = time.monotonic() + MAX_MEDIA_SECONDS
    history, message, files, system_text, trailing_tools = conversation(messages)
    if not message and not files and not trailing_tools:
        raise ValueError("messages must include a user message")

    # The upstream safety check rejects an oversized latest message, so
    # forward all but the tail as earlier user turns; content is unchanged.
    chunks = _split_message_bytes(message)
    if len(chunks) > 1:
        history.extend([chunk, "", []] for chunk in chunks[:-1])
        message = chunks[-1]

    # Official 4.7 instruct-mode sampling defaults; client values always win.
    def clamp_num(value: Any, default: Any, low: Any, high: Any, cast: Any = float) -> Any:
        if value is None:
            return default
        try:
            result = cast(value)
        except (TypeError, ValueError, OverflowError):
            raise ValueError("invalid numeric parameter") from None
        if isinstance(result, float) and not math.isfinite(result):
            raise ValueError("invalid numeric parameter")
        return max(low, min(high, result))

    temperature = clamp_num(body.get("temperature"), 0.7, 0.0, 2.0)
    top_p = clamp_num(body.get("top_p"), 0.95, 0.01, 1.0)
    top_k = clamp_num(body.get("top_k"), 100, 0, 200, int)

    requested_max_tokens = body.get("max_completion_tokens")
    if requested_max_tokens is None:
        requested_max_tokens = body.get("max_tokens")
    max_tokens = clamp_num(requested_max_tokens, CONFIG["default_max_tokens"],
                           1, MAX_OUTPUT_TOKENS, int)

    max_frames = clamp_num(body.get("max_frames"), 64, 1, 64, int)
    beam_width = clamp_num(body.get("beam_width"), 2, 2, 8, int)

    template_kwargs = body.get("chat_template_kwargs")
    if not isinstance(template_kwargs, dict):
        template_kwargs = {}
    thinking = bool(
        body.get("thinking", body.get("enable_thinking", template_kwargs.get("enable_thinking", False)))
    )

    tools, tool_choice = normalize_tools(body.get("tools"), body.get("tool_choice", "auto"))

    all_files = list(files)
    for turn in history:
        if len(turn) > 2 and isinstance(turn[2], list):
            all_files.extend(turn[2])
    if len(all_files) > 64:
        raise ValueError("A conversation can contain at most 64 media files")
    videos = [
        item for item in all_files
        if isinstance(item, dict) and (
            str(item.get("mime_type") or "").startswith("video/")
            or Path(str(item.get("orig_name") or item.get("path") or "")).suffix.lower() in VIDEO_EXTENSIONS
        )
    ]
    if len(videos) > 1:
        raise ValueError("Only one video is supported per request")
    if videos and len(videos) != len(all_files):
        raise ValueError("Images and video cannot be mixed in one request")
    has_video = bool(videos)

    # Official 4.7 guidance: 16x downsample / 1 slice for video, 4x / 36 for images.
    if body.get("downsample_mode") in (None, "auto"):
        downsample_mode = "16x" if has_video else "4x"
    else:
        downsample_mode = str(body["downsample_mode"])
        if downsample_mode not in ("4x", "16x"):
            raise ValueError("downsample_mode must be '4x' or '16x'")
    max_slice_nums = clamp_num(body.get("max_slice_nums"), 1 if has_video else 36, 1, 64, int)

    stream = bool(body.get("stream", False))
    data = [
        message,
        history,
        files or None,
        thinking,
        max_tokens,
        temperature,
        top_p,
        top_k,
        max_frames,
        "Greedy" if temperature <= 0 else "Sampling",
        stream,
        beam_width,
        downsample_mode,
        max_slice_nums,
        tools,
        tool_choice,
        trailing_tools or None,
        MODEL,
    ]
    # The server rejects prompt + requested output over CONTEXT_TOKENS, so a
    # default 16384 output silently caps usable prompt at 245760 tokens.
    # Shrink the requested output to fit the estimated prompt instead.
    size_bytes, est_tokens = payload_stats(data)
    _PAYLOAD_STATS.value = (size_bytes, est_tokens)
    budget = CONTEXT_TOKENS - CONTEXT_SAFETY_TOKENS - est_tokens
    if budget < data[4]:
        clamped = min(data[4], max(budget, MIN_OUTPUT_TOKENS))
        if clamped != data[4]:
            sys.stderr.write(
                f"[proxy] clamped max_tokens {data[4]} -> {clamped} (est_prompt_tokens={est_tokens})\n"
            )
        data[4] = clamped
    if os.environ.get("PROXY_DEBUG") == "1":
        print(
            f"[debug] stream={stream} temp={temperature} top_p={top_p} top_k={top_k} "
            f"max_tokens={data[4]} thinking={thinking} tools={len(tools or [])} "
            f"messages={len(messages)} history={len(history)} system_chars={len(system_text)} "
            f"images={len(files)} trailing_tools={len(trailing_tools)} video={has_video} "
            f"downsample={downsample_mode} slices={max_slice_nums}",
            flush=True,
        )
    return data


def _retrying(call: Any, attempts: int = RETRY_ATTEMPTS, sent_flag: list | None = None) -> Any:
    """Retry transient Space failures; timeouts and client errors pass through.

    With sent_flag (a one-element list the caller sets once a non-idempotent
    POST may have reached the server), I/O failures after that point are not
    retried: the server may already have accepted the work. Explicit HTTP
    error responses are still retried, honoring Retry-After.
    """
    for attempt in range(attempts):
        delay = 2.0 * (attempt + 1)  # sleeps sum to roughly 30 s over 6 attempts
        try:
            return call()
        except urllib.error.HTTPError as exc:
            if exc.code not in RETRYABLE_STATUS or attempt == attempts - 1:
                raise
            retry_after = exc.headers.get("Retry-After") if exc.headers else None
            try:
                delay = max(delay, min(30.0, float(retry_after))) if retry_after else delay
            except ValueError:
                pass
            exc.close()
        except (urllib.error.URLError, ConnectionError, http.client.HTTPException) as exc:
            # HTTPException covers BadStatusLine/RemoteDisconnected, which a
            # pooled connection can raise when the server closed it while idle.
            if sent_flag and sent_flag[0]:
                raise
            if isinstance(getattr(exc, "reason", None), TimeoutError) or attempt == attempts - 1:
                raise
        except TimeoutError:
            raise
        sys.stderr.write(f"[proxy] retrying after attempt {attempt + 1} failed\n")
        time.sleep(delay + random.uniform(0, delay * 0.25))
    raise RuntimeError("unreachable")


class _PooledSSE:
    """Iterable wrapper over a pooled SSE connection; draining it releases the
    connection back to the pool."""

    def __init__(self, conn: http.client.HTTPSConnection, response, pool: ConnectionPool,
                 event_id: str = "") -> None:
        self._conn = conn
        self._resp = response
        self._pool = pool
        self._closed = False
        self.event_id = event_id

    def __iter__(self) -> "_PooledSSE":
        return self

    def __next__(self) -> bytes:
        line = self._resp.readline(MAX_SSE_LINE_BYTES + 1)
        if len(line) > MAX_SSE_LINE_BYTES:
            raise RuntimeError("Space SSE line is too large")
        if not line:
            raise StopIteration
        return line

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        sock = self._conn.sock
        try:
            # The Space closes the stream right after the final event, so this
            # drain is normally instant and leaves the connection reusable.
            # Bound it by total time and bytes: a response that will not EOF
            # quickly is discarded instead of pinning a pool connection.
            old_timeout = sock.gettimeout() if sock is not None else None
            deadline = time.monotonic() + 2.0
            drained = 0
            reusable = False
            try:
                while True:
                    remaining = deadline - time.monotonic()
                    if remaining <= 0:
                        break
                    if sock is not None:
                        sock.settimeout(remaining)
                    chunk = self._resp.read(65536)
                    if not chunk:
                        reusable = True
                        break
                    drained += len(chunk)
                    if drained > 65536:
                        break
            finally:
                if sock is not None:
                    sock.settimeout(old_timeout)
            if reusable:
                self._pool.release(self._conn)
            else:
                self._pool.discard(self._conn)
        except Exception:
            self._pool.discard(self._conn)


def open_event_stream(data: list) -> "_PooledSSE":
    """Submit a prediction and return the SSE response on a pooled connection."""
    serialized = json.dumps({"data": data}).encode()  # once, reused by every retry
    sent = [False]
    event = _retrying(
        lambda: _http_json(space_api("/call/predict"), {"data": data},
                           sent_state=sent, payload_bytes=serialized),
        sent_flag=sent)
    if not isinstance(event, dict):
        raise RuntimeError("Space did not return an event object")
    event_id = event.get("event_id")
    if not event_id:
        raise RuntimeError("Space did not return an event_id")
    pool = _pool_for(CONFIG["space"])

    def connect():
        conn = pool.acquire()
        try:
            conn.request(
                "GET",
                space_api(f"/call/predict/{event_id}"),
                headers={"Accept": "text/event-stream", "User-Agent": USER_AGENT},
            )
            resp = conn.getresponse()
            if resp.status != 200:
                detail = resp.read(2000).decode(errors="replace")
                target = space_api(f"/call/predict/{event_id}")
                raise urllib.error.HTTPError(target, resp.status, detail[:2000], resp.headers,
                                             io.BytesIO(detail.encode()))
            return conn, resp
        except Exception:
            pool.discard(conn)
            raise

    conn, resp = _retrying(connect)
    return _PooledSSE(conn, resp, pool, event_id=str(event_id))


def _event_error_message(parsed: Any) -> str:
    if isinstance(parsed, dict) and isinstance(parsed.get("error"), str):
        return parsed["error"][:2000]
    return str(parsed)[:2000]


def read_events(response: Any):
    """Yield (event_name, parsed_json) pairs from a Gradio SSE stream."""
    data_lines: list[str] = []
    event_bytes = 0
    event_name = "message"
    for raw in response:
        line = raw.decode("utf-8", errors="replace").rstrip("\r\n")
        if line.startswith("event:"):
            event_name = line[6:].strip()
        elif line.startswith("data:"):
            event_bytes += len(raw)
            if event_bytes > MAX_SSE_EVENT_BYTES:
                raise RuntimeError("Space SSE event is too large")
            data_lines.append(line[5:].lstrip())
        elif line == "" and data_lines:
            payload = "\n".join(data_lines)
            data_lines = []
            event_bytes = 0
            try:
                parsed = json.loads(payload)
            except json.JSONDecodeError:
                continue
            yield event_name, parsed
            event_name = "message"
    if data_lines:
        try:
            yield event_name, json.loads("\n".join(data_lines))
        except json.JSONDecodeError:
            pass


def snapshot_of(parsed: Any) -> dict | None:
    if isinstance(parsed, list) and parsed and isinstance(parsed[0], dict):
        return parsed[0]
    if isinstance(parsed, dict):
        return parsed
    return None


# --------------------------------------------------------------------------
# OpenAI response helpers
# --------------------------------------------------------------------------

def completion_id() -> str:
    return "chatcmpl-" + uuid.uuid4().hex[:24]


class SpaceError(RuntimeError):
    """The Space reported an `error` SSE event for a predict request."""

    def __init__(self, message: str, stale_uploads: bool = False) -> None:
        super().__init__(message)
        self.message = message
        self.stale_uploads = stale_uploads


def read_final_snapshot(response: Any) -> dict:
    """Drain a non-streaming predict owned by the caller; return final snapshot.

    Raises SpaceError (with stale_uploads set when the Space lost uploaded
    files, e.g. after a restart) on an upstream error event.
    """
    final = None
    completed = False
    for event_name, parsed in read_events(response):
        if event_name == "error":
            message = _event_error_message(parsed)
            raise SpaceError(message, stale_uploads=clear_stale_uploads(message))
        snapshot = snapshot_of(parsed)
        if snapshot:
            final = snapshot
        if event_name == "complete":
            completed = True
            break
    if final is None:
        raise RuntimeError("Space returned no result")
    if not completed:
        raise RuntimeError("Space stream ended before completion")
    return final


def map_finish(reason: Any) -> str:
    return reason if reason in ("stop", "length", "tool_calls", "content_filter") else "stop"


def build_completion(snapshot: dict) -> dict:
    message: dict = {"role": "assistant", "content": snapshot.get("content") or None}
    if snapshot.get("reasoning"):
        message["reasoning_content"] = snapshot["reasoning"]
    if snapshot.get("tool_calls"):
        message["tool_calls"] = snapshot["tool_calls"]
    finish = map_finish(snapshot.get("finish_reason"))
    if snapshot.get("tool_calls") and finish == "stop":
        # The Space reports "stop" even for tool calls; OpenAI clients
        # branch on "tool_calls" to decide whether to execute them.
        finish = "tool_calls"
    result = {
        "id": completion_id(),
        "object": "chat.completion",
        "created": int(time.time()),
        "model": MODEL,
        "choices": [{
            "index": 0,
            "message": message,
            "finish_reason": finish,
        }],
    }
    if snapshot.get("usage"):
        result["usage"] = snapshot["usage"]
    return result


def chunk(cid: str, delta: dict, finish: str | None = None) -> dict:
    return {
        "id": cid,
        "object": "chat.completion.chunk",
        "created": int(time.time()),
        "model": MODEL,
        "choices": [{"index": 0, "delta": delta, "finish_reason": finish}],
    }


# --------------------------------------------------------------------------
# HTTP server
# --------------------------------------------------------------------------

def _upstream_error_detail(text: str) -> tuple[str | None, str]:
    """Pull (code, message) out of an embedded ModelBest error JSON, if any."""
    start = text.find("{")
    if start < 0:
        return None, text
    try:
        parsed, _ = json.JSONDecoder().raw_decode(text[start:])
    except ValueError:
        return None, text
    error = parsed.get("error") if isinstance(parsed, dict) else None
    if not isinstance(error, dict):
        return None, text
    code = error.get("code")
    message = error.get("message")
    return (str(code) if code is not None else None,
            message if isinstance(message, str) and message else text)


def _special_upstream_error(text: str) -> tuple[int, str, str] | None:
    code, detail = _upstream_error_detail(text)
    if code == "moderation_invalid_input" or "moderation_invalid_input" in text or "请求内容过长" in text:
        return 400, ("Latest message is too long for the upstream safety check "
                     "(limit is roughly 500 KB per message). Shorten it or split it "
                     "into smaller messages, then retry."), "invalid_request_error"
    if "maximum context length is" in text:
        clean = detail if detail != text else (
            "prompt plus requested output exceeds the 262144-token context limit")
        return 400, (f"Context window exceeded: {clean} Shorten the conversation "
                     "(compact earlier turns) or reduce max_tokens."), "invalid_request_error"
    return None


def space_error(exc: Exception) -> tuple[int, str, str]:
    """Map a Space failure to (HTTP status, message, OpenAI error type)."""
    if isinstance(exc, SpaceError):
        special = _special_upstream_error(exc.message)
        if special:
            return special
        # The Space reported an `error` SSE event. Invalid requests come back
        # as 400-class errors; everything else is an upstream failure.
        if "HTTP 400" in exc.message or "must be one of" in exc.message:
            _, detail = _upstream_error_detail(exc.message)
            return 400, detail, "invalid_request_error"
        if "HTTP 429" in exc.message or "queue" in exc.message.lower():
            return 429, exc.message, "rate_limit_error"
        lowered = exc.message.lower()
        if "timed out" in lowered or "timeout" in lowered:
            return 504, exc.message, "upstream_error"
        return 502, exc.message, "upstream_error"
    if isinstance(exc, urllib.error.HTTPError):
        try:
            detail = exc.read(2000).decode(errors="replace")
        except Exception:
            detail = str(exc)
        finally:
            exc.close()
        clear_stale_uploads(detail)
        special = _special_upstream_error(detail)
        if special:
            return special
        if exc.code == 429:
            return 429, f"Space queue is full (HTTP 429): {detail}", "rate_limit_error"
        if exc.code in (401, 403):
            return 502, f"Space authorization failed (HTTP {exc.code}): {detail}", "upstream_error"
        if exc.code in (408, 504):
            return 504, f"Space timed out (HTTP {exc.code}): {detail}", "upstream_error"
        if 400 <= exc.code < 500:
            return 400, f"Space rejected the request (HTTP {exc.code}): {detail}", "invalid_request_error"
        return 503, f"Space unavailable (HTTP {exc.code}): {detail}", "upstream_error"
    if isinstance(exc, TimeoutError) or isinstance(getattr(exc, "reason", None), TimeoutError):
        return 504, f"Space timed out: {exc}", "upstream_error"
    if isinstance(exc, urllib.error.URLError):
        return 503, f"Space unavailable: {exc.reason}", "upstream_error"
    return 502, f"Space error: {exc}", "upstream_error"


class Server(ThreadingHTTPServer):
    daemon_threads = True
    request_queue_size = 128
    _thread_slots = threading.BoundedSemaphore(MAX_HANDLER_THREADS)

    def process_request(self, request, client_address):
        if not self._thread_slots.acquire(blocking=False):
            sys.stderr.write(f"[proxy] rejected connection over thread cap from {client_address}\n")
            request.close()
            return
        try:
            super().process_request(request, client_address)
        except Exception:
            self._thread_slots.release()
            raise

    def process_request_thread(self, request, client_address):
        try:
            super().process_request_thread(request, client_address)
        finally:
            self._thread_slots.release()

    def handle_error(self, request, client_address):
        exc = sys.exception()
        kind = type(exc).__name__ if exc else "unknown"
        sys.stderr.write(f"[proxy] connection error from {client_address}: {kind}\n")


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    timeout = 120

    def version_string(self) -> str:
        return f"MiniCPMProxy/{PROXY_VERSION}"

    def log_message(self, fmt: str, *args: Any) -> None:
        sys.stderr.write("[proxy] " + fmt % args + "\n")

    def handle(self) -> None:
        # Idle keep-alive connections hit the socket timeout; that is normal.
        try:
            super().handle()
        except (TimeoutError, ConnectionError):
            pass

    def _cors(self) -> None:
        origin = CONFIG["cors_origin"]
        if not origin:
            return
        self.send_header("Access-Control-Allow-Origin", origin)
        self.send_header("Vary", "Origin")
        self.send_header("Access-Control-Allow-Headers", "Authorization, Content-Type")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")

    def _json(self, status: int, payload: dict) -> None:
        raw = json.dumps(payload).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Content-Length", str(len(raw)))
        self._cors()
        self.end_headers()
        self.wfile.write(raw)

    _GENERIC_5XX = {
        500: "Internal proxy error",
        502: "Upstream Space error",
        503: "Upstream Space unavailable",
        504: "Upstream Space timed out",
    }

    def _error(self, status: int, message: str, kind: str = "invalid_request_error") -> None:
        if status >= 500:
            detail = message[:500].replace("\r", " ").replace("\n", " ")
            sys.stderr.write(f"[proxy] {status} {kind}: {detail}\n")
            message = self._GENERIC_5XX.get(status, "Internal proxy error")
        self._json(status, {"error": {"message": message, "type": kind, "param": None, "code": None}})

    def _authorized(self) -> bool:
        if not CONFIG["api_key"]:
            return True
        header = self.headers.get("Authorization", "").strip()
        supplied = header[7:].strip() if header.lower().startswith("bearer ") else header
        return hmac.compare_digest(supplied.encode(), CONFIG["api_key"].encode())

    def do_OPTIONS(self) -> None:
        if self._has_request_framing():
            self.close_connection = True
        self.send_response(204)
        self._cors()
        self.send_header("Content-Length", "0")
        self.end_headers()

    def _route_path(self) -> str:
        try:
            return urllib.parse.urlsplit(self.path).path.rstrip("/")
        except ValueError:
            return "\x00invalid"

    def _has_request_framing(self) -> bool:
        return bool(self.headers.get_all("Content-Length") or self.headers.get_all("Transfer-Encoding"))

    def _loopback_host_ok(self) -> bool:
        bound = self.server.server_address[0]
        if bound not in ("127.0.0.1", "::1", "localhost"):
            return True
        host = (self.headers.get("Host") or "").strip()
        if host.startswith("["):
            name = host[1:].split("]", 1)[0]
        else:
            name = host.split(":", 1)[0]
        return name.lower() in ("localhost", "127.0.0.1", "::1")

    def _models_payload(self) -> dict:
        return {
            "object": "list",
            "data": [{"id": MODEL, "object": "model", "created": 0, "owned_by": "openbmb"}],
        }

    def _health_payload(self) -> dict:
        pool = _POOLS.get(CONFIG["space"])
        with _CACHE_LOCK:
            uploads = len(_UPLOAD_CACHE)
            medias = len(_MEDIA_CACHE)
        with _ACTIVE_LOCK:
            active = _ACTIVE_REQUESTS
        return {
            "status": "ok",
            "version": PROXY_VERSION,
            "uptime_seconds": int(time.monotonic() - _STARTED),
            "mode": "space",
            "space": CONFIG["space"],
            "model": MODEL,
            "default_max_tokens": CONFIG["default_max_tokens"],
            "auth": "required" if CONFIG["api_key"] else "disabled",
            "cors_origin": CONFIG["cors_origin"],
            "active_requests": active,
            "pool": pool.snapshot() if pool else {"created": 0, "idle": 0},
            "upload_cache_entries": uploads,
            "media_cache_entries": medias,
        }

    def do_GET(self) -> None:
        if self._has_request_framing():
            self.close_connection = True
        if not self._loopback_host_ok():
            self._error(403, "Invalid Host header")
            return
        path = self._route_path()
        if path in ("/v1/models", "/models"):
            if not self._authorized():
                self._error(401, "Invalid API key", "authentication_error")
                return
            self._json(200, self._models_payload())
        elif path in ("/health", "/healthz"):
            # Unauthenticated probes get the minimum; details need the key.
            self._json(200, self._health_payload() if self._authorized() else {"status": "ok"})
        else:
            self._error(404, "Not found")

    def do_HEAD(self) -> None:
        if self._has_request_framing():
            self.close_connection = True
        if not self._loopback_host_ok():
            self.send_response(403)
            self.send_header("Content-Length", "0")
            self.end_headers()
            return
        path = self._route_path()
        if path in ("/health", "/healthz"):
            payload = self._health_payload() if self._authorized() else {"status": "ok"}
            raw = json.dumps(payload).encode()
            status = 200
        elif path in ("/v1/models", "/models"):
            if not self._authorized():
                self.send_response(401)
                self.send_header("Content-Length", "0")
                self.end_headers()
                return
            raw = json.dumps(self._models_payload()).encode()
            status = 200
        else:
            self.send_response(404)
            self.send_header("Content-Length", "0")
            self.end_headers()
            return
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Content-Length", str(len(raw)))
        self._cors()
        self.end_headers()

    def _method_not_allowed(self) -> None:
        # Any request body stays unread, so this connection cannot be reused.
        self.close_connection = True
        self._error(405, "Method not allowed")

    do_PUT = _method_not_allowed
    do_DELETE = _method_not_allowed
    do_PATCH = _method_not_allowed

    def do_POST(self) -> None:
        if self._route_path() not in ("/v1/chat/completions", "/chat/completions"):
            self.close_connection = True
            self._error(404, "Not found")
            return
        if not self._loopback_host_ok():
            self.close_connection = True
            self._error(403, "Invalid Host header")
            return
        if not self._authorized():
            # The body has not been read; close instead of parsing it as a
            # new request on a keep-alive connection.
            self.close_connection = True
            self._error(401, "Invalid API key", "authentication_error")
            return
        origin = self.headers.get("Origin")
        if origin is not None and origin.strip() != (CONFIG["cors_origin"] or ""):
            self.close_connection = True
            self._error(403, "Origin not allowed")
            return
        try:
            declared = int(self.headers.get("Content-Length") or 0)
            if declared < 0:
                declared = MAX_REQUEST_BYTES
        except ValueError:
            declared = MAX_REQUEST_BYTES
        cost = max(1, min(MAX_ACTIVE_REQUESTS,
                          (declared + SLOT_UNIT_BYTES - 1) // SLOT_UNIT_BYTES if declared else 1))
        if not _REQUEST_SLOTS.acquire(cost):
            self.close_connection = True
            self._error(429, "Proxy is busy; retry shortly", "rate_limit_error")
            return
        _active_add(1)
        try:
            self._handle_post()
        finally:
            _active_add(-1)
            _REQUEST_SLOTS.release(cost)

    def _handle_post(self) -> None:
        started = time.monotonic()
        body_read = False
        try:
            content_type = self.headers.get("Content-Type")
            if content_type is not None and content_type.split(";")[0].strip().lower() != "application/json":
                self.close_connection = True
                raise ValueError("Content-Type must be application/json")
            if self.headers.get_all("Transfer-Encoding"):
                # BaseHTTPRequestHandler does not decode chunked bodies.
                self.close_connection = True
                raise ValueError("Chunked request bodies are not supported")
            lengths = self.headers.get_all("Content-Length") or []
            if len(lengths) != 1:
                self.close_connection = True
                raise ValueError("Exactly one Content-Length header is required")
            if not re.fullmatch(r"[0-9]+", lengths[0].strip()):
                self.close_connection = True
                raise ValueError("Invalid Content-Length")
            length = int(lengths[0].strip())
            if length > MAX_REQUEST_BYTES:
                # The body is not read, so the connection cannot be reused.
                self.close_connection = True
                self._error(413, f"Request body exceeds {MAX_REQUEST_BYTES} bytes")
                return
            # Total deadline, not per-recv: a trickling client cannot hold a
            # slot past BODY_READ_TIMEOUT by sending a byte at a time.
            sock = self.connection
            old_timeout = sock.gettimeout() if sock is not None else None
            deadline = time.monotonic() + BODY_READ_TIMEOUT
            chunks: list[bytes] = []
            remaining = length
            try:
                while remaining > 0:
                    left = deadline - time.monotonic()
                    if left <= 0:
                        raise TimeoutError("request body read timed out")
                    if sock is not None:
                        sock.settimeout(left)
                    body_chunk = self.rfile.read(min(65536, remaining))
                    if not body_chunk:
                        break
                    chunks.append(body_chunk)
                    remaining -= len(body_chunk)
                raw_body = b"".join(chunks)
            finally:
                if sock is not None:
                    sock.settimeout(old_timeout)
            body = json.loads(raw_body or b"{}")
            body_read = True
            if not isinstance(body, dict):
                raise ValueError("Request body must be a JSON object")
            data = build_payload(body)
        except (urllib.error.URLError, TimeoutError) as exc:
            if not body_read:
                self.close_connection = True
                self._error(408, "Request body timed out")
                return
            status, message, kind = space_error(exc)
            self._error(status, message, kind)
            return
        except RuntimeError as exc:
            if not body_read:
                self.close_connection = True
            self._error(502, f"Space error: {exc}", "upstream_error")
            return
        except Exception as exc:
            if not body_read:
                self.close_connection = True
            if isinstance(exc, ValueError):
                self._error(400, str(exc))
            else:
                traceback.print_exc()
                self._error(500, "Internal proxy error", "upstream_error")
            return

        stream = bool(body.get("stream", False))
        stream_options = body.get("stream_options")
        include_usage = isinstance(stream_options, dict) and bool(stream_options.get("include_usage"))
        cid = completion_id()
        stats = getattr(_PAYLOAD_STATS, "value", None) or payload_stats(data)
        sys.stderr.write(
            f"[proxy] chat cid={cid} stream={stream} messages={len(body.get('messages') or [])} "
            f"payload_bytes={stats[0]} est_prompt_tokens={stats[1]} max_tokens={data[4]}\n"
        )

        try:
            response = open_event_stream(data)
        except Exception as exc:
            status, message, kind = space_error(exc)
            self._error(status, message, kind)
            return
        sys.stderr.write(f"[proxy] submitted cid={cid} event_id={getattr(response, 'event_id', '')}\n")

        try:
            if not stream:
                attempt = 0
                while True:
                    try:
                        final = read_final_snapshot(response)
                        break
                    except SpaceError as exc:
                        if attempt or not exc.stale_uploads:
                            raise
                        # Uploaded files vanished (Space restart): caches are
                        # already clear, so rebuild once to re-upload them.
                        attempt += 1
                        sys.stderr.write("[proxy] retrying once after stale upload cache clear\n")
                        try:
                            data = build_payload(body)
                            response.close()
                            response = open_event_stream(data)
                        except ValueError as rebuild_exc:
                            self._error(400, str(rebuild_exc))
                            return
                usage = final.get("usage") if isinstance(final, dict) else None
                if not isinstance(usage, dict):
                    usage = {}
                sys.stderr.write(
                    f"[proxy] done cid={cid} duration_ms={int((time.monotonic() - started) * 1000)} "
                    f"prompt_tokens={usage.get('prompt_tokens')} "
                    f"completion_tokens={usage.get('completion_tokens')}\n"
                )
                self._json(200, build_completion(final))
                return

            # Peek at the first event before committing to a 200 SSE response:
            # a stale-upload error here can rebuild/retry once, and other
            # early errors can still be returned as a proper HTTP status.
            events = read_events(response)
            first = None
            attempt = 0
            while True:
                first = next(events, None)
                if first is None or first[0] != "error":
                    break
                message = _event_error_message(first[1])
                if attempt == 0 and clear_stale_uploads(message):
                    attempt += 1
                    sys.stderr.write("[proxy] retrying once after stale upload cache clear\n")
                    try:
                        data = build_payload(body)
                        response.close()
                        response = open_event_stream(data)
                    except ValueError as rebuild_exc:
                        self._error(400, str(rebuild_exc))
                        return
                    events = read_events(response)
                    continue
                status, clean, kind = space_error(SpaceError(message))
                self._error(status, clean, kind)
                return

            def _pending_then_rest():
                if first is not None:
                    yield first
                yield from events

            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream; charset=utf-8")
            self.send_header("Cache-Control", "no-cache")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("Connection", "close")
            self._cors()
            self.end_headers()
            self.close_connection = True

            def send(payload: dict) -> None:
                self.wfile.write(f"data: {json.dumps(payload, ensure_ascii=False)}\n\n".encode())
                self.wfile.flush()

            send(chunk(cid, {"role": "assistant", "content": ""}))
            body = None  # type: ignore[assignment]  # free the retained request copy during generation
            data = None  # type: ignore[assignment]

            prev_content = ""
            prev_reasoning = ""
            final = None
            completed = False
            stream_failed = False
            buffered_tool_calls: list | None = None
            for event_name, parsed in _pending_then_rest():
                if event_name == "error":
                    message = _event_error_message(parsed)
                    clear_stale_uploads(message)
                    detail = message[:500].replace("\r", " ").replace("\n", " ")
                    status, clean_message, kind = space_error(SpaceError(message))
                    sys.stderr.write(f"[proxy] upstream stream error (HTTP {status}): {detail}\n")
                    if status >= 500:
                        clean_message = self._GENERIC_5XX.get(status, "Upstream Space error")
                    send({"error": {"message": clean_message, "type": kind}})
                    stream_failed = True
                    break
                snapshot = snapshot_of(parsed)
                if not snapshot:
                    continue
                final = snapshot

                # Gradio snapshots are cumulative; forward only the new tail.
                content = snapshot.get("content") or ""
                reasoning = snapshot.get("reasoning") or ""
                delta: dict = {}
                new_content = content[len(prev_content):] if content.startswith(prev_content) else content
                if new_content:
                    delta["content"] = new_content
                    prev_content = content
                new_reasoning = reasoning[len(prev_reasoning):] if reasoning.startswith(prev_reasoning) else reasoning
                if new_reasoning:
                    delta["reasoning_content"] = new_reasoning
                    prev_reasoning = reasoning
                if snapshot.get("tool_calls"):
                    buffered_tool_calls = snapshot["tool_calls"]
                if delta:
                    send(chunk(cid, delta))
                if event_name == "complete":
                    completed = True
                    break

            if stream_failed:
                # Terminate the SSE stream without a success finish_reason.
                self.wfile.write(b"data: [DONE]\n\n")
                self.wfile.flush()
                return
            if final is None:
                raise RuntimeError("Space returned no result")
            if not completed:
                raise RuntimeError("Space stream ended before completion")

            usage = (final or {}).get("usage") if isinstance(final, dict) else None
            if not isinstance(usage, dict):
                usage = {}
            sys.stderr.write(
                f"[proxy] done cid={cid} duration_ms={int((time.monotonic() - started) * 1000)} "
                f"prompt_tokens={usage.get('prompt_tokens')} "
                f"completion_tokens={usage.get('completion_tokens')}\n"
            )
            if buffered_tool_calls:
                send(chunk(cid, {"tool_calls": [
                    {**call, "index": index} for index, call in enumerate(buffered_tool_calls)
                ]}))

            finish = map_finish((final or {}).get("finish_reason"))
            if buffered_tool_calls and finish == "stop":
                finish = "tool_calls"
            send(chunk(cid, {}, finish))
            if include_usage and (final or {}).get("usage"):
                usage_chunk = chunk(cid, {}, None)
                usage_chunk["choices"] = []
                usage_chunk["usage"] = final["usage"]
                send(usage_chunk)
            self.wfile.write(b"data: [DONE]\n\n")
            self.wfile.flush()
        except (BrokenPipeError, ConnectionResetError):
            pass
        except Exception as exc:
            try:
                if stream:
                    detail = str(exc)[:500].replace("\r", " ").replace("\n", " ")
                    sys.stderr.write(f"[proxy] stream error: {detail}\n")
                    self.wfile.write(
                        f'data: {json.dumps({"error": {"message": "Upstream Space error", "type": "upstream_error"}})}\n\n'.encode()
                    )
                    self.wfile.write(b"data: [DONE]\n\n")
                    self.wfile.flush()
                else:
                    status, message, kind = space_error(exc)
                    self._error(status, message, kind)
            except Exception:
                pass
        finally:
            response.close()


def main() -> None:
    parser = argparse.ArgumentParser(description="OpenAI-compatible proxy for the MiniCPM-V 4.7 demo Space")
    parser.add_argument("--space", default=SPACE_URL, help="Space base URL")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8010)
    parser.add_argument("--api-key", default=None, help="Require this key as Bearer token")
    parser.add_argument("--api-key-file", default=None, help="Read the required key from this file")
    parser.add_argument(
        "--allow-no-auth",
        action="store_true",
        help="Run without authentication; only for a trusted local machine",
    )
    parser.add_argument(
        "--cors-origin",
        default=None,
        help="Allow browser CORS from this origin, e.g. http://localhost:3000",
    )
    parser.add_argument("--timeout", type=float, default=660.0)
    parser.add_argument(
        "--default-max-tokens",
        type=int,
        default=DEFAULT_MAX_TOKENS,
        help=f"max_tokens used when the client omits it (1-{MAX_OUTPUT_TOKENS}, default {DEFAULT_MAX_TOKENS})",
    )
    args = parser.parse_args()

    if not math.isfinite(args.timeout) or args.timeout <= 0:
        parser.error("--timeout must be positive")

    if not 1 <= args.default_max_tokens <= MAX_OUTPUT_TOKENS:
        parser.error(f"--default-max-tokens must be between 1 and {MAX_OUTPUT_TOKENS}")

    space_parsed = urllib.parse.urlsplit(args.space)
    if space_parsed.scheme not in ("http", "https") or not space_parsed.hostname:
        parser.error("--space must be an http(s) URL with a host")

    if args.allow_no_auth and (args.api_key or args.api_key_file):
        parser.error("--allow-no-auth cannot be combined with --api-key/--api-key-file")

    if args.api_key:
        sys.stderr.write("[proxy] warning: --api-key is visible in the process list; prefer --api-key-file\n")

    api_key = args.api_key
    if args.api_key_file and not args.allow_no_auth:
        key_path = Path(args.api_key_file)
        try:
            if key_path.stat().st_mode & 0o077:
                parser.error(f"{args.api_key_file} is accessible by group/other; refusing to start (use chmod 600)")
            api_key = key_path.read_text(encoding="utf-8").strip()
        except OSError as exc:
            parser.error(f"cannot read {args.api_key_file}: {exc}")
        if not api_key:
            parser.error(f"{args.api_key_file} is empty; refusing to run without authentication")

    if args.allow_no_auth:
        api_key = None

    if not api_key and not args.allow_no_auth:
        parser.error(
            "an API key is required; use --api-key/--api-key-file, "
            "or --allow-no-auth only for a trusted local machine"
        )

    if api_key and len(api_key) < 16:
        parser.error("API key must be at least 16 characters")

    cors_origin = (args.cors_origin or "").strip() or None
    if cors_origin and cors_origin != "*":
        parsed = urllib.parse.urlsplit(cors_origin)
        if (parsed.scheme not in ("http", "https") or not parsed.netloc
                or parsed.path not in ("", "/") or parsed.query or parsed.fragment):
            parser.error("--cors-origin must be an origin such as https://example.com")
        cors_origin = f"{parsed.scheme}://{parsed.netloc}"

    CONFIG.update(
        space=args.space,
        timeout=args.timeout,
        api_key=api_key,
        default_max_tokens=args.default_max_tokens,
        cors_origin=cors_origin,
    )
    server = Server((args.host, args.port), Handler)
    print(f"OpenAI-compatible endpoint: http://{args.host}:{args.port}/v1  [mode: space]", flush=True)
    print(f"Space: {args.space}  (serves {MODEL} only)", flush=True)
    print(f"Auth: {'required' if api_key else 'disabled'}  CORS: {cors_origin or 'disabled'}", flush=True)

    stopping: list[int] = []

    def _stop(signum, frame):
        if stopping:
            return
        stopping.append(signum)
        threading.Thread(target=server.shutdown, daemon=True).start()

    signal.signal(signal.SIGTERM, _stop)
    signal.signal(signal.SIGINT, _stop)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        # shutdown() returns at once when the signal thread already ran it.
        shutdown_thread = threading.Thread(target=server.shutdown, daemon=True)
        shutdown_thread.start()
        shutdown_thread.join(timeout=5)
        deadline = time.monotonic() + SHUTDOWN_DRAIN_SECONDS
        while time.monotonic() < deadline:
            with _ACTIVE_LOCK:
                active = _ACTIVE_REQUESTS
            if not active:
                break
            time.sleep(0.1)
        server.server_close()
        for pool in list(_POOLS.values()):
            pool.close_all()
        print("[proxy] stopped", flush=True)


if __name__ == "__main__":
    main()
