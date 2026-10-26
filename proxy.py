#!/usr/bin/env python3
"""OpenAI-compatible shim for the openbmb/MiniCPM-V-4.7-Demo Hugging Face Space.

The Space only exposes a Gradio API (`/gradio_api/call/predict`). This process
translates OpenAI Chat Completions requests into calls to that Gradio API and
streams the result back in OpenAI SSE format.

Standard library only -- no pip install required.

    python3 proxy.py --port 8010

Then point any OpenAI client at http://127.0.0.1:8010/v1.
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import json
import mimetypes
import os
import re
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
MODELS = ("MiniCPM-V-4.7-1B", "MiniCPM-V-4.7-35B-A3B")
DEFAULT_MODEL = "MiniCPM-V-4.7-35B-A3B"
MAX_UPLOAD_BYTES = 100 * 1024 * 1024
VIDEO_EXTENSIONS = {".mp4", ".mkv", ".mov", ".avi", ".flv", ".wmv", ".webm", ".m4v"}

CONFIG = {
    "space": SPACE_URL,
    "timeout": 660.0,
    "api_key": None,
}

_UPLOAD_CACHE: dict[str, dict] = {}
_CACHE_LOCK = threading.Lock()


# --------------------------------------------------------------------------
# Space helpers
# --------------------------------------------------------------------------

def space_api(path: str) -> str:
    return f"{CONFIG['space'].rstrip('/')}/gradio_api{path}"


def _http_json(url: str, payload: dict | None = None) -> Any:
    data = json.dumps(payload).encode() if payload is not None else None
    req = urllib.request.Request(
        url,
        data=data,
        headers={"Content-Type": "application/json", "User-Agent": "hf-space-openai-proxy/1.0"},
    )
    with urllib.request.urlopen(req, timeout=CONFIG["timeout"]) as resp:
        return json.loads(resp.read().decode())


def upload_bytes(data: bytes, filename: str, mime: str) -> dict:
    """Upload one file to the Space and return a Gradio FileData dict."""
    digest = hashlib.sha256(data).hexdigest()
    with _CACHE_LOCK:
        if digest in _UPLOAD_CACHE:
            return _UPLOAD_CACHE[digest]

    boundary = "----proxy" + uuid.uuid4().hex
    safe_name = re.sub(r"[^A-Za-z0-9._-]+", "_", filename) or "upload"
    head = (
        f"--{boundary}\r\n"
        f'Content-Disposition: form-data; name="files"; filename="{safe_name}"\r\n'
        f"Content-Type: {mime}\r\n\r\n"
    ).encode()
    tail = f"\r\n--{boundary}--\r\n".encode()
    body = head + data + tail

    url = space_api("/upload?upload_id=" + uuid.uuid4().hex)
    req = urllib.request.Request(
        url,
        data=body,
        headers={
            "Content-Type": f"multipart/form-data; boundary={boundary}",
            "Content-Length": str(len(body)),
            "User-Agent": "hf-space-openai-proxy/1.0",
        },
    )
    with urllib.request.urlopen(req, timeout=CONFIG["timeout"]) as resp:
        paths = json.loads(resp.read().decode())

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
        _UPLOAD_CACHE[digest] = file_data
    return file_data


def load_media(url: str) -> tuple[bytes, str, str]:
    """Return (bytes, filename, mime) for a data: URL or an http(s) URL."""
    if url.startswith("data:"):
        match = re.match(r"data:([^;,]*)(;base64)?,(.*)", url, re.S)
        if not match:
            raise ValueError("Invalid data URL")
        mime = match.group(1) or "application/octet-stream"
        raw = match.group(3)
        data = base64.b64decode(raw) if match.group(2) else urllib.parse.unquote_to_bytes(raw)
        ext = mimetypes.guess_extension(mime.split(";")[0]) or ".bin"
        if ext == ".jpe":
            ext = ".jpg"
        return data, f"upload-{hashlib.sha256(data).hexdigest()[:12]}{ext}", mime.split(";")[0]

    req = urllib.request.Request(url, headers={"User-Agent": "hf-space-openai-proxy/1.0"})
    with urllib.request.urlopen(req, timeout=120) as resp:
        length = resp.headers.get("Content-Length")
        if length and int(length) > MAX_UPLOAD_BYTES:
            raise ValueError("Media file is larger than 100 MB")
        data = resp.read(MAX_UPLOAD_BYTES + 1)
        if len(data) > MAX_UPLOAD_BYTES:
            raise ValueError("Media file is larger than 100 MB")
        mime = (resp.headers.get("Content-Type") or "").split(";")[0].strip()
    path = urllib.parse.urlparse(url).path
    filename = urllib.parse.unquote(path.rsplit("/", 1)[-1]) or "download"
    if not mimetypes.guess_type(filename)[0] and mime:
        filename += mimetypes.guess_extension(mime) or ""
    if not mime:
        mime = mimetypes.guess_type(filename)[0] or "application/octet-stream"
    return data, filename, mime


def media_to_file(url: str) -> dict:
    data, filename, mime = load_media(url)
    if not (mime.startswith("image/") or mime.startswith("video/")):
        raise ValueError(f"Unsupported media type: {mime}")
    return upload_bytes(data, filename, mime)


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


def _tool_content(value: Any) -> str:
    if isinstance(value, str):
        return value
    if value is None:
        return ""
    return json.dumps(value, ensure_ascii=False)


def sanitize_tool_events(events: list[dict]) -> list[dict]:
    """Keep only complete assistant-tool_call/tool_result blocks.

    The Space validates tool history strictly: every call needs a matching
    result and results cannot appear without their call. Clients such as
    OpenCode send the same shape, but this keeps a malformed turn from failing
    the whole request.
    """
    cleaned: list[dict] = []
    index = 0
    while index < len(events):
        event = events[index]
        if event.get("role") == "assistant" and event.get("tool_calls"):
            calls = []
            for call in event["tool_calls"]:
                if not isinstance(call, dict) or call.get("type") != "function":
                    continue
                function = call.get("function") or {}
                call_id = call.get("id")
                name = function.get("name")
                arguments = function.get("arguments")
                if not isinstance(call_id, str) or not call_id or not isinstance(name, str) or not name:
                    continue
                if not isinstance(arguments, str):
                    arguments = json.dumps(arguments or {}, ensure_ascii=False)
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
            text, _ = parse_content(msg.get("content"))
            turn = turns[-1] if turns else new_turn()
            if msg.get("tool_calls"):
                turn["tools"].append({
                    "role": "assistant",
                    "content": text or None,
                    "tool_calls": msg["tool_calls"],
                })
            if text:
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
    if not name:
        return DEFAULT_MODEL
    short = str(name).rsplit("/", 1)[-1]
    for model in MODELS:
        if short.lower() == model.lower():
            return model
    aliases = {
        "minicpm-v": DEFAULT_MODEL,
        "minicpm-v-4.7": DEFAULT_MODEL,
        "minicpm-v-4.7-demo": DEFAULT_MODEL,
    }
    if short.lower() in aliases:
        return aliases[short.lower()]
    raise ValueError(f"Unknown model '{name}'. Available: {', '.join(MODELS)}")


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


def build_payload(body: dict) -> tuple[list, str]:
    messages = body.get("messages")
    if not isinstance(messages, list) or not messages:
        raise ValueError("messages must be a non-empty array")

    model = normalize_model(body.get("model"))
    history, message, files, system_text, trailing_tools = conversation(messages)

    temperature = float(body.get("temperature", 0.7))
    top_p = float(body.get("top_p", 0.95))
    top_k = int(body.get("top_k", 100))
    generation_mode = "Greedy" if temperature <= 0 else "Sampling"

    max_tokens = body.get("max_completion_tokens", body.get("max_tokens", 1024))
    max_tokens = max(1, min(16384, int(max_tokens)))

    template_kwargs = body.get("chat_template_kwargs") or {}
    thinking = bool(
        body.get("thinking", body.get("enable_thinking", template_kwargs.get("enable_thinking", False)))
    )

    tools, tool_choice = normalize_tools(body.get("tools"), body.get("tool_choice", "auto"))

    all_files = list(files)
    for turn in history:
        if len(turn) > 2 and isinstance(turn[2], list):
            all_files.extend(turn[2])
    has_video = any(
        str(item.get("mime_type") or "").startswith("video/")
        or Path(str(item.get("orig_name") or item.get("path") or "")).suffix.lower() in VIDEO_EXTENSIONS
        for item in all_files
        if isinstance(item, dict)
    )

    if body.get("downsample_mode") in (None, "auto"):
        downsample_mode = "16x" if has_video else "4x"
    else:
        downsample_mode = str(body["downsample_mode"])
    if body.get("max_slice_nums") is None:
        max_slice_nums = 1 if has_video else 36
    else:
        max_slice_nums = max(1, min(64, int(body["max_slice_nums"])))

    stream = bool(body.get("stream", False))
    if os.environ.get("PROXY_DEBUG") == "1":
        print(
            f"[debug] model={model} stream={stream} temp={temperature} top_p={top_p} "
            f"top_k={top_k} max_tokens={max_tokens} thinking={thinking} "
            f"tools={len(tools or [])} messages={len(messages)} history={len(history)} "
            f"system_chars={len(system_text)} images={len(files)} trailing_tools={len(trailing_tools)} "
            f"video={has_video} downsample={downsample_mode} slices={max_slice_nums}",
            flush=True,
        )
    data = [
        message,
        history,
        files or None,
        thinking,
        max_tokens,
        max(0.0, min(2.0, temperature)),
        max(0.01, min(1.0, top_p)),
        max(0, min(200, top_k)),
        max(1, min(64, int(body.get("max_frames", 64)))),
        generation_mode,
        stream,
        max(2, min(8, int(body.get("beam_width", 2)))),
        downsample_mode,
        max_slice_nums,
        tools,
        tool_choice,
        trailing_tools or None,
        model,
    ]
    return data, model


def open_event_stream(data: list) -> Any:
    """Submit a prediction and return the SSE response object."""
    event = _http_json(space_api("/call/predict"), {"data": data})
    event_id = event.get("event_id")
    if not event_id:
        raise RuntimeError(f"Space did not return an event_id: {event}")
    req = urllib.request.Request(
        space_api(f"/call/predict/{event_id}"),
        headers={"Accept": "text/event-stream", "User-Agent": "hf-space-openai-proxy/1.0"},
    )
    return urllib.request.urlopen(req, timeout=CONFIG["timeout"])


def read_events(response: Any):
    """Yield decoded JSON payloads from a Gradio SSE stream."""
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


def map_finish(reason: Any) -> str:
    return reason if reason in ("stop", "length", "tool_calls", "content_filter") else "stop"


def build_completion(model: str, snapshot: dict) -> dict:
    message: dict = {"role": "assistant", "content": snapshot.get("content") or None}
    if snapshot.get("reasoning"):
        message["reasoning_content"] = snapshot["reasoning"]
    if snapshot.get("tool_calls"):
        message["tool_calls"] = snapshot["tool_calls"]
    result = {
        "id": completion_id(),
        "object": "chat.completion",
        "created": int(time.time()),
        "model": model,
        "choices": [{
            "index": 0,
            "message": message,
            "finish_reason": map_finish(snapshot.get("finish_reason")),
        }],
    }
    if snapshot.get("usage"):
        result["usage"] = snapshot["usage"]
    return result


def chunk(model: str, cid: str, delta: dict, finish: str | None = None) -> dict:
    return {
        "id": cid,
        "object": "chat.completion.chunk",
        "created": int(time.time()),
        "model": model,
        "choices": [{"index": 0, "delta": delta, "finish_reason": finish}],
    }


# --------------------------------------------------------------------------
# HTTP server
# --------------------------------------------------------------------------

class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, fmt: str, *args: Any) -> None:
        sys.stderr.write("[proxy] " + fmt % args + "\n")

    def _cors(self) -> None:
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Headers", "*")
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
        self._json(status, {"error": {"message": message, "type": kind, "code": status}})

    def _authorized(self) -> bool:
        if not CONFIG["api_key"]:
            return True
        header = self.headers.get("Authorization", "")
        return header.removeprefix("Bearer ").strip() == CONFIG["api_key"]

    def do_OPTIONS(self) -> None:
        self.send_response(204)
        self._cors()
        self.send_header("Content-Length", "0")
        self.end_headers()

    def do_GET(self) -> None:
        if self.path.rstrip("/") in ("/v1/models", "/models"):
            self._json(200, {
                "object": "list",
                "data": [
                    {"id": model, "object": "model", "created": 0, "owned_by": "openbmb"}
                    for model in MODELS
                ],
            })
        elif self.path.rstrip("/") in ("/health", "/healthz"):
            self._json(200, {"status": "ok", "space": CONFIG["space"]})
        else:
            self._error(404, "Not found")

    def do_POST(self) -> None:
        if self.path.rstrip("/") not in ("/v1/chat/completions", "/chat/completions"):
            self._error(404, "Not found")
            return
        if not self._authorized():
            self._error(401, "Invalid API key", "authentication_error")
            return

        try:
            length = int(self.headers.get("Content-Length", "0"))
            body = json.loads(self.rfile.read(length) or b"{}")
            if not isinstance(body, dict):
                raise ValueError("Request body must be a JSON object")
            data, model = build_payload(body)
        except Exception as exc:
            self._error(400, str(exc))
            return

        stream = bool(body.get("stream", False))
        include_usage = bool((body.get("stream_options") or {}).get("include_usage"))
        cid = completion_id()

        try:
            response = open_event_stream(data)
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode(errors="replace")[:2000]
            self._error(502, f"Space HTTP {exc.code}: {detail}", "upstream_error")
            return
        except Exception as exc:
            self._error(502, f"Space unavailable: {exc}", "upstream_error")
            return

        try:
            if not stream:
                final = None
                for event_name, parsed in read_events(response):
                    if event_name == "error":
                        raise RuntimeError(str(parsed)[:2000])
                    snapshot = snapshot_of(parsed)
                    if snapshot:
                        final = snapshot
                    if event_name == "complete":
                        break
                if final is None:
                    raise RuntimeError("Space returned no result")
                self._json(200, build_completion(model, final))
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

            send(chunk(model, cid, {"role": "assistant", "content": ""}))

            prev_content = ""
            prev_reasoning = ""
            final = None
            buffered_tool_calls: list | None = None
            for event_name, parsed in read_events(response):
                if event_name == "error":
                    send({"error": {"message": str(parsed)[:2000], "type": "upstream_error"}})
                    break
                snapshot = snapshot_of(parsed)
                if not snapshot:
                    continue
                final = snapshot

                content = snapshot.get("content") or ""
                reasoning = snapshot.get("reasoning") or ""
                delta: dict = {}
                if content.startswith(prev_content):
                    new_content = content[len(prev_content):]
                else:
                    new_content = content
                if new_content:
                    delta["content"] = new_content
                    prev_content = content
                if reasoning.startswith(prev_reasoning):
                    new_reasoning = reasoning[len(prev_reasoning):]
                else:
                    new_reasoning = reasoning
                if new_reasoning:
                    delta["reasoning_content"] = new_reasoning
                    prev_reasoning = reasoning
                if snapshot.get("tool_calls"):
                    buffered_tool_calls = snapshot["tool_calls"]
                if delta:
                    send(chunk(model, cid, delta))
                if event_name == "complete":
                    break

            if buffered_tool_calls:
                send(chunk(model, cid, {"tool_calls": [
                    {**call, "index": index} for index, call in enumerate(buffered_tool_calls)
                ]}))

            finish = map_finish((final or {}).get("finish_reason"))
            if buffered_tool_calls and finish == "stop":
                finish = "tool_calls"
            send(chunk(model, cid, {}, finish))
            if include_usage and (final or {}).get("usage"):
                usage_chunk = chunk(model, cid, {}, None)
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
                    self.wfile.write(f'data: {json.dumps({"error": {"message": str(exc)[:2000], "type": "upstream_error"}})}\n\n'.encode())
                    self.wfile.write(b"data: [DONE]\n\n")
                    self.wfile.flush()
                else:
                    self._error(502, str(exc), "upstream_error")
            except Exception:
                pass
        finally:
            response.close()


def main() -> None:
    parser = argparse.ArgumentParser(description="OpenAI-compatible proxy for a Gradio Space")
    parser.add_argument("--space", default=SPACE_URL, help="Space base URL")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8010)
    parser.add_argument("--api-key", default=None, help="Require this key as Bearer token")
    parser.add_argument("--api-key-file", default=None, help="Read the required key from this file")
    parser.add_argument("--timeout", type=float, default=660.0)
    args = parser.parse_args()

    api_key = args.api_key
    if args.api_key_file:
        api_key = Path(args.api_key_file).read_text(encoding="utf-8").strip()
    CONFIG.update(space=args.space, timeout=args.timeout, api_key=api_key)
    server = ThreadingHTTPServer((args.host, args.port), Handler)
    server.daemon_threads = True
    print(f"OpenAI-compatible endpoint: http://{args.host}:{args.port}/v1", flush=True)
    print(f"Upstream Space: {args.space}", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
