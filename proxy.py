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
import mimetypes
import os
import queue
import re
import select
import socket
import ssl
import sys
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

SPACE_URL = "https://openbmb-minicpm-v-4-7-demo.hf.space"
MODEL = "MiniCPM-V-4.7-35B-A3B"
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
# A client that trickles its request body must not hold a proxy slot (and an
# upstream connection slot) indefinitely; cap the body-read duration.
BODY_READ_TIMEOUT = 30.0
RETRY_ATTEMPTS = 6
RETRYABLE_STATUS = {429, 500, 502, 503, 504}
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
_REQUEST_SLOTS = threading.BoundedSemaphore(MAX_ACTIVE_REQUESTS)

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
        self._timeout = timeout
        self._idle: "queue.Queue[http.client.HTTPSConnection]" = queue.Queue()
        self._created = 0
        self._cond = threading.Condition(_POOL_LOCK)

    def _connect(self) -> http.client.HTTPSConnection:
        conn = http.client.HTTPSConnection(self._host, self._port, timeout=self._timeout,
                                           context=_SSL_CONTEXT)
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

    def acquire(self) -> http.client.HTTPSConnection:
        with self._cond:
            self._prune()
        while True:
            try:
                conn = self._idle.get_nowait()
                return conn
            except queue.Empty:
                pass
            # No idle slot; open one new connection. Cap total connections so
            # a burst of requests cannot open unbounded sockets.
            with self._cond:
                if self._created < POOL_SIZE:
                    return self._connect()
            # Allowed cap reached: wait for a connection to be returned.
            with self._cond:
                self._cond.wait(timeout=5.0)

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
        while not self._idle.empty():
            conn = self._idle.get_nowait()
            try:
                conn.close()
            except Exception:
                pass
        with self._cond:
            self._created = 0


def _pool_for(base: str) -> ConnectionPool:
    with _POOL_LOCK:
        pool = _POOLS.get(base)
        if pool is None:
            pool = ConnectionPool(base, CONFIG["timeout"])
            _POOLS[base] = pool
        return pool


def clear_stale_uploads(message: str) -> None:
    """A Space restart invalidates uploaded paths; re-upload on the next try."""
    if "File is unavailable" in message or "upload it again" in message:
        with _CACHE_LOCK:
            _UPLOAD_CACHE.clear()
            _MEDIA_CACHE.clear()


def space_api(path: str) -> str:
    return f"{CONFIG['space'].rstrip('/')}/gradio_api{path}"


def _http_json(url: str, payload: dict | None = None) -> Any:
    """POST JSON to a gradio_api URL over a pooled keep-alive connection."""
    data = json.dumps(payload).encode() if payload is not None else None
    pool = _pool_for(CONFIG["space"])
    conn = pool.acquire()
    try:
        conn.request("POST", url, body=data, headers={
            "Content-Type": "application/json",
            "User-Agent": "hf-space-openai-proxy/1.0",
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
            raise urllib.error.HTTPError(url, resp.status, detail[:300], resp.headers,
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


def upload_bytes(data: bytes, filename: str, mime: str) -> dict:
    """Upload one file to the Space and return a Gradio FileData dict."""
    digest = hashlib.sha256(data).hexdigest()
    now = time.monotonic()
    with _CACHE_LOCK:
        cached = _UPLOAD_CACHE.get(digest)
        if cached and now - cached[0] < UPLOAD_CACHE_TTL:
            return cached[1]
        if cached:
            _UPLOAD_CACHE.pop(digest, None)

    boundary = "----proxy" + uuid.uuid4().hex
    safe_name = re.sub(r"[^A-Za-z0-9._-]+", "_", filename) or "upload"
    head = (
        f"--{boundary}\r\n"
        f'Content-Disposition: form-data; name="files"; filename="{safe_name}"\r\n'
        f"Content-Type: {mime}\r\n\r\n"
    ).encode()
    body = head + data + f"\r\n--{boundary}--\r\n".encode()

    url = space_api("/upload?upload_id=" + uuid.uuid4().hex)
    pool = _pool_for(CONFIG["space"])

    def upload_once() -> Any:
        conn = pool.acquire()
        try:
            conn.request("POST", url, body=body, headers={
                "Content-Type": f"multipart/form-data; boundary={boundary}",
                "Content-Length": str(len(body)),
                "User-Agent": "hf-space-openai-proxy/1.0",
            })
            resp = conn.getresponse()
            raw = resp.read(MAX_JSON_BYTES + 1)
            if len(raw) > MAX_JSON_BYTES:
                raise RuntimeError("Space upload response is too large")
            if not 200 <= resp.status < 300:
                detail = raw.decode(errors="replace")
                raise urllib.error.HTTPError(url, resp.status, detail[:300], resp.headers,
                                             io.BytesIO(detail.encode()))
            try:
                return json.loads(raw.decode())
            except ValueError as exc:
                raise RuntimeError(f"Space upload returned invalid JSON: {exc}") from exc
        except urllib.error.HTTPError:
            pool.release(conn)
            raise
        except Exception:
            pool.discard(conn)
            raise
        pool.release(conn)
        return None

    try:
        paths = _retrying(upload_once)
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
        now = time.monotonic()
        expired = [key for key, (stamp, _) in _UPLOAD_CACHE.items() if now - stamp >= UPLOAD_CACHE_TTL]
        for key in expired:
            _UPLOAD_CACHE.pop(key, None)
        while len(_UPLOAD_CACHE) >= UPLOAD_CACHE_MAX:
            _UPLOAD_CACHE.pop(next(iter(_UPLOAD_CACHE)))
        _UPLOAD_CACHE[digest] = (now, file_data)
    return file_data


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


def validate_media_url(url: str) -> None:
    """Reject media URLs that point at non-public addresses (SSRF guard).

    Best effort: the URL is resolved before the request, and every redirect
    is revalidated. DNS rebinding between the check and the connection is
    still possible; keep the proxy bound to localhost for untrusted clients.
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


class _MediaRedirectHandler(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        validate_media_url(newurl)
        return super().redirect_request(req, fp, code, msg, headers, newurl)


# Direct connections only: an environment HTTP proxy could bypass the
# address checks above by connecting to a private target on our behalf.
_MEDIA_OPENER = urllib.request.build_opener(
    urllib.request.ProxyHandler({}), _MediaRedirectHandler
)


def load_media(url: str) -> tuple[bytes, str, str]:
    """Return (bytes, filename, mime) for a data: URL or an http(s) URL."""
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
        return data, f"upload-{hashlib.sha256(data).hexdigest()[:12]}{ext}", mime

    validate_media_url(url)
    req = urllib.request.Request(url, headers={"User-Agent": "hf-space-openai-proxy/1.0"})
    try:
        with _MEDIA_OPENER.open(req, timeout=120) as resp:
            length = resp.headers.get("Content-Length")
            try:
                declared = int(length) if length else 0
            except ValueError:
                declared = 0
            if declared > MAX_UPLOAD_BYTES:
                raise ValueError("Media file is larger than 100 MB")
            data = resp.read(MAX_UPLOAD_BYTES + 1)
            if len(data) > MAX_UPLOAD_BYTES:
                raise ValueError("Media file is larger than 100 MB")
            mime = (resp.headers.get("Content-Type") or "").split(";")[0].strip().lower()
            if not re.fullmatch(r"[\w.+-]+/[\w.+-]+", mime):
                mime = ""
    except ValueError:
        raise
    except urllib.error.HTTPError as exc:
        raise ValueError(f"Media URL returned HTTP {exc.code}") from exc
    except (urllib.error.URLError, TimeoutError, ConnectionError, http.client.HTTPException) as exc:
        reason = getattr(exc, "reason", exc)
        raise ValueError(f"Could not fetch media URL: {reason}") from exc
    path = urllib.parse.urlparse(url).path
    name = urllib.parse.unquote(path.rsplit("/", 1)[-1])
    guessed = mimetypes.guess_type(name)[0] or ""
    if not mime or not (mime.startswith("image/") or mime.startswith("video/")):
        if guessed.startswith(("image/", "video/")):
            mime = guessed
    if not mime:
        mime = "application/octet-stream"
    ext = media_extension(mime, name)
    filename = f"upload-{hashlib.sha256(data).hexdigest()[:12]}{ext}"
    return data, filename, mime


def media_to_file(url: str) -> dict:
    # Cache the finished FileData, not just the upload: a long history must
    # not re-download the same URL (or fail if the URL's signature expired).
    key = hashlib.sha256(url.encode("utf-8", "surrogatepass")).hexdigest()
    now = time.monotonic()
    with _CACHE_LOCK:
        cached = _MEDIA_CACHE.get(key)
        if cached and now - cached[0] < MEDIA_CACHE_TTL:
            return cached[1]
        if cached:
            _MEDIA_CACHE.pop(key, None)

    data, filename, mime = load_media(url)
    if not (mime.startswith("image/") or mime.startswith("video/")):
        raise ValueError(f"Unsupported media type: {mime}")
    file_data = upload_bytes(data, filename, mime)

    with _CACHE_LOCK:
        now = time.monotonic()
        expired = [k for k, (stamp, _) in _MEDIA_CACHE.items() if now - stamp >= MEDIA_CACHE_TTL]
        for k in expired:
            _MEDIA_CACHE.pop(k, None)
        while len(_MEDIA_CACHE) >= MEDIA_CACHE_MAX:
            _MEDIA_CACHE.pop(next(iter(_MEDIA_CACHE)))
        _MEDIA_CACHE[key] = (now, file_data)
    return file_data


def text_of(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "".join(
            str(part.get("text", ""))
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
            texts.append(str(part.get("text", "")))
        elif kind in ("image_url", "input_image", "image"):
            image = part.get("image_url") or part.get("image") or {}
            url = image.get("url") if isinstance(image, dict) else image
            if not isinstance(url, str) or not url:
                raise ValueError("image_url part is missing a URL")
            files.append(media_to_file(url))
        elif kind == "video_url":
            video = part.get("video_url") or {}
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


def _tool_content(value: Any) -> str:
    if isinstance(value, str):
        return value
    if isinstance(value, list):
        text = text_of(value)
        if text:
            return text
    if value is None:
        return ""
    return json.dumps(value, ensure_ascii=False)


def sanitize_tool_events(events: list[dict]) -> list[dict]:
    """Keep only complete assistant-tool_call/tool_result blocks.

    The Space validates tool history strictly: every call needs a matching
    result and results cannot appear without their call.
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

            if len(results) == len(calls):
                cleaned.append({
                    "role": "assistant",
                    "content": event.get("content") or None,
                    "tool_calls": calls,
                })
                cleaned.extend(results[call["id"]] for call in calls)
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
                turn["assistant"] = text
        elif role == "tool":
            turn = turns[-1] if turns else new_turn()
            turn["tools"].append({
                "role": "tool",
                "tool_call_id": msg.get("tool_call_id"),
                "content": msg.get("content"),
            })
        else:
            raise ValueError(f"Unsupported message role: {role}")

    for turn in turns:
        turn["tools"] = sanitize_tool_events(turn["tools"])

    if turns and not turns[-1]["assistant"]:
        current = turns.pop()
    else:
        current = {"user": "", "assistant": "", "files": [], "tools": []}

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
        name = (choice.get("function") or {}).get("name")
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


def build_payload(body: dict) -> list:
    """OpenAI request body -> the Space's 18-element /predict data list."""
    messages = body.get("messages")
    if not isinstance(messages, list) or not messages:
        raise ValueError("messages must be a non-empty array")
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
    history, message, files, system_text, trailing_tools = conversation(messages)
    if not message and not files and not trailing_tools:
        raise ValueError("messages must include a user message")

    # Official 4.7 instruct-mode sampling defaults; client values always win.
    temperature = body.get("temperature")
    temperature = 0.7 if temperature is None else max(0.0, min(2.0, float(temperature)))
    top_p = body.get("top_p")
    top_p = 0.95 if top_p is None else max(0.01, min(1.0, float(top_p)))
    top_k = body.get("top_k")
    top_k = 100 if top_k is None else max(0, min(200, int(top_k)))

    requested_max_tokens = body.get("max_completion_tokens")
    if requested_max_tokens is None:
        requested_max_tokens = body.get("max_tokens")
    if requested_max_tokens is None:
        requested_max_tokens = CONFIG["default_max_tokens"]
    max_tokens = max(1, min(MAX_OUTPUT_TOKENS, int(requested_max_tokens)))

    max_frames = body.get("max_frames")
    max_frames = 64 if max_frames is None else max(1, min(64, int(max_frames)))
    beam_width = body.get("beam_width")
    beam_width = 2 if beam_width is None else max(2, min(8, int(beam_width)))

    template_kwargs = body.get("chat_template_kwargs") or {}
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
    if body.get("max_slice_nums") is None:
        max_slice_nums = 1 if has_video else 36
    else:
        max_slice_nums = max(1, min(64, int(body["max_slice_nums"])))

    stream = bool(body.get("stream", False))
    if os.environ.get("PROXY_DEBUG") == "1":
        print(
            f"[debug] stream={stream} temp={temperature} top_p={top_p} top_k={top_k} "
            f"max_tokens={max_tokens} thinking={thinking} tools={len(tools or [])} "
            f"messages={len(messages)} history={len(history)} system_chars={len(system_text)} "
            f"images={len(files)} trailing_tools={len(trailing_tools)} video={has_video} "
            f"downsample={downsample_mode} slices={max_slice_nums}",
            flush=True,
        )
    return [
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


def _retrying(call: Any, attempts: int = RETRY_ATTEMPTS) -> Any:
    """Retry transient Space failures; timeouts and client errors pass through."""
    for attempt in range(attempts):
        try:
            return call()
        except urllib.error.HTTPError as exc:
            if exc.code not in RETRYABLE_STATUS or attempt == attempts - 1:
                raise
            exc.close()
        except (urllib.error.URLError, ConnectionError, http.client.HTTPException) as exc:
            # HTTPException covers BadStatusLine/RemoteDisconnected, which a
            # pooled connection can raise when the server closed it while idle.
            if isinstance(getattr(exc, "reason", None), TimeoutError) or attempt == attempts - 1:
                raise
        except TimeoutError:
            raise
        # Six attempts over roughly 30 seconds: 2 + 4 + 6 + 8 + 10.
        time.sleep(2.0 * (attempt + 1))
    raise RuntimeError("unreachable")


class _PooledSSE:
    """Iterable wrapper over a pooled SSE connection; draining it releases the
    connection back to the pool."""

    def __init__(self, conn: http.client.HTTPSConnection, response, pool: ConnectionPool) -> None:
        self._conn = conn
        self._resp = response
        self._pool = pool
        self._closed = False

    def __iter__(self) -> "_PooledSSE":
        return self

    def __next__(self) -> bytes:
        line = self._resp.readline()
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
            # drain is fast; it leaves the connection reusable. Bound the drain
            # so a stuck upstream stream cannot pin the connection forever, and
            # restore the original timeout afterwards.
            old_timeout = sock.gettimeout() if sock is not None else None
            if sock is not None:
                sock.settimeout(5.0)
            try:
                self._resp.read()
            finally:
                if sock is not None:
                    sock.settimeout(old_timeout)
            self._pool.release(self._conn)
        except Exception:
            self._pool.discard(self._conn)


def open_event_stream(data: list) -> "_PooledSSE":
    """Submit a prediction and return the SSE response on a pooled connection."""
    event = _retrying(lambda: _http_json(space_api("/call/predict"), {"data": data}))
    event_id = event.get("event_id")
    if not event_id:
        raise RuntimeError(f"Space did not return an event_id: {event}")
    pool = _pool_for(CONFIG["space"])

    def connect():
        conn = pool.acquire()
        try:
            conn.request(
                "GET",
                space_api(f"/call/predict/{event_id}"),
                headers={"Accept": "text/event-stream", "User-Agent": "hf-space-openai-proxy/1.0"},
            )
            resp = conn.getresponse()
            if resp.status != 200:
                detail = resp.read(2000).decode(errors="replace")
                target = space_api(f"/call/predict/{event_id}")
                raise urllib.error.HTTPError(target, resp.status, detail[:300], resp.headers,
                                             io.BytesIO(detail.encode()))
            return conn, resp
        except Exception:
            pool.discard(conn)
            raise

    conn, resp = _retrying(connect)
    return _PooledSSE(conn, resp, pool)


def read_events(response: Any):
    """Yield (event_name, parsed_json) pairs from a Gradio SSE stream."""
    data_lines: list[str] = []
    event_name = "message"
    for raw in response:
        line = raw.decode("utf-8", errors="replace").rstrip("\r\n")
        if line.startswith("event:"):
            event_name = line[6:].strip()
        elif line.startswith("data:"):
            data_lines.append(line[5:].lstrip())
        elif line == "" and data_lines:
            payload = "\n".join(data_lines)
            data_lines = []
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

    def __init__(self, message: str) -> None:
        super().__init__(message)
        self.message = message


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

def space_error(exc: Exception) -> tuple[int, str, str]:
    """Map a Space failure to (HTTP status, message, OpenAI error type)."""
    if isinstance(exc, SpaceError):
        # The Space reported an `error` SSE event. Invalid requests come back
        # as 400-class errors; everything else is an upstream failure.
        if "HTTP 400" in exc.message or "must be one of" in exc.message:
            return 400, exc.message, "invalid_request_error"
        if "HTTP 429" in exc.message or "queue" in exc.message.lower():
            return 429, exc.message, "rate_limit_error"
        return 502, exc.message, "upstream_error"
    if isinstance(exc, urllib.error.HTTPError):
        try:
            detail = exc.read(2000).decode(errors="replace")
        except Exception:
            detail = str(exc)
        finally:
            exc.close()
        clear_stale_uploads(detail)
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


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    timeout = 120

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
        self.send_header("Content-Length", str(len(raw)))
        self._cors()
        self.end_headers()
        self.wfile.write(raw)

    def _error(self, status: int, message: str, kind: str = "invalid_request_error") -> None:
        if status >= 500:
            detail = message[:500].replace("\r", " ").replace("\n", " ")
            sys.stderr.write(f"[proxy] {status} {kind}: {detail}\n")
        self._json(status, {"error": {"message": message, "type": kind, "param": None, "code": None}})

    def _authorized(self) -> bool:
        if not CONFIG["api_key"]:
            return True
        header = self.headers.get("Authorization", "").strip()
        supplied = header[7:].strip() if header.lower().startswith("bearer ") else header
        return hmac.compare_digest(supplied.encode(), CONFIG["api_key"].encode())

    def do_OPTIONS(self) -> None:
        self.send_response(204)
        self._cors()
        self.send_header("Content-Length", "0")
        self.end_headers()

    def do_GET(self) -> None:
        if self.path.rstrip("/") in ("/v1/models", "/models"):
            self._json(200, {
                "object": "list",
                "data": [{"id": MODEL, "object": "model", "created": 0, "owned_by": "openbmb"}],
            })
        elif self.path.rstrip("/") in ("/health", "/healthz"):
            self._json(200, {
                "status": "ok",
                "mode": "space",
                "space": CONFIG["space"],
                "model": MODEL,
                "default_max_tokens": CONFIG["default_max_tokens"],
                "auth": "required" if CONFIG["api_key"] else "disabled",
                "cors_origin": CONFIG["cors_origin"],
            })
        else:
            self._error(404, "Not found")

    def do_POST(self) -> None:
        if self.path.rstrip("/") not in ("/v1/chat/completions", "/chat/completions"):
            self.close_connection = True
            self._error(404, "Not found")
            return
        if not self._authorized():
            # The body has not been read; close instead of parsing it as a
            # new request on a keep-alive connection.
            self.close_connection = True
            self._error(401, "Invalid API key", "authentication_error")
            return
        if not _REQUEST_SLOTS.acquire(blocking=False):
            self.close_connection = True
            self._error(429, "Proxy is busy; retry shortly", "rate_limit_error")
            return
        try:
            self._handle_post()
        finally:
            _REQUEST_SLOTS.release()

    def _handle_post(self) -> None:
        body_read = False
        try:
            if self.headers.get("Transfer-Encoding"):
                # BaseHTTPRequestHandler does not decode chunked bodies.
                self.close_connection = True
                raise ValueError("Chunked request bodies are not supported")
            lengths = self.headers.get_all("Content-Length") or []
            if len(lengths) != 1:
                self.close_connection = True
                raise ValueError("Exactly one Content-Length header is required")
            length = int(lengths[0])
            if length < 0:
                self.close_connection = True
                raise ValueError("Invalid Content-Length")
            if length > MAX_REQUEST_BYTES:
                # The body is not read, so the connection cannot be reused.
                self.close_connection = True
                self._error(413, f"Request body exceeds {MAX_REQUEST_BYTES} bytes")
                return
            sock = self.connection
            old_timeout = sock.gettimeout() if sock is not None else None
            if sock is not None:
                sock.settimeout(BODY_READ_TIMEOUT)
            try:
                body = json.loads(self.rfile.read(length) or b"{}")
            finally:
                if sock is not None:
                    sock.settimeout(old_timeout)
            body_read = True
            if not isinstance(body, dict):
                raise ValueError("Request body must be a JSON object")
            data = build_payload(body)
        except (urllib.error.URLError, TimeoutError) as exc:
            if not body_read:
                self.close_connection = True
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
            self._error(400, str(exc))
            return

        stream = bool(body.get("stream", False))
        stream_options = body.get("stream_options")
        include_usage = isinstance(stream_options, dict) and bool(stream_options.get("include_usage"))
        cid = completion_id()

        try:
            response = open_event_stream(data)
        except Exception as exc:
            status, message, kind = space_error(exc)
            self._error(status, message, kind)
            return

        try:
            if not stream:
                final = None
                completed = False
                for event_name, parsed in read_events(response):
                    if event_name == "error":
                        message = str(parsed)[:2000]
                        if isinstance(parsed, dict) and isinstance(parsed.get("error"), str):
                            message = parsed["error"][:2000]
                        clear_stale_uploads(message)
                        raise SpaceError(message)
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
                self._json(200, build_completion(final))
                return

            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream; charset=utf-8")
            self.send_header("Cache-Control", "no-cache")
            self.send_header("Connection", "close")
            self._cors()
            self.end_headers()
            self.close_connection = True

            def send(payload: dict) -> None:
                self.wfile.write(f"data: {json.dumps(payload, ensure_ascii=False)}\n\n".encode())
                self.wfile.flush()

            send(chunk(cid, {"role": "assistant", "content": ""}))

            prev_content = ""
            prev_reasoning = ""
            final = None
            completed = False
            stream_failed = False
            buffered_tool_calls: list | None = None
            for event_name, parsed in read_events(response):
                if event_name == "error":
                    message = str(parsed)[:2000]
                    if isinstance(parsed, dict) and isinstance(parsed.get("error"), str):
                        message = parsed["error"][:2000]
                    clear_stale_uploads(message)
                    detail = message[:500].replace("\r", " ").replace("\n", " ")
                    status, _, kind = space_error(SpaceError(message))
                    sys.stderr.write(f"[proxy] upstream stream error (HTTP {status}): {detail}\n")
                    send({"error": {"message": message, "type": kind}})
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
                        f'data: {json.dumps({"error": {"message": str(exc)[:2000], "type": "upstream_error"}})}\n\n'.encode()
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

    if args.timeout <= 0:
        parser.error("--timeout must be positive")

    api_key = args.api_key
    if args.api_key_file and not args.allow_no_auth:
        try:
            api_key = Path(args.api_key_file).read_text(encoding="utf-8").strip()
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
        default_max_tokens=max(1, min(MAX_OUTPUT_TOKENS, args.default_max_tokens)),
        cors_origin=cors_origin,
    )
    server = Server((args.host, args.port), Handler)
    print(f"OpenAI-compatible endpoint: http://{args.host}:{args.port}/v1  [mode: space]", flush=True)
    print(f"Space: {args.space}  (serves {MODEL} only)", flush=True)
    print(f"Auth: {'required' if api_key else 'disabled'}  CORS: {cors_origin or 'disabled'}", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
