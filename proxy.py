#!/usr/bin/env python3
"""OpenAI-compatible shim for MiniCPM-V 4.7 with two upstream modes.

Space mode (default): the openbmb/MiniCPM-V-4.7-Demo Hugging Face Space only
exposes a Gradio API (`/gradio_api/call/predict`). OpenAI Chat Completions
requests are translated into calls to that Gradio API and streamed back in
OpenAI SSE format.

    python3 proxy.py --port 8010

Direct mode: skip the Space entirely and forward to an OpenAI-compatible
upstream (api.modelbest.cn / api.modelbest.ai). This is the recommended mode
while every public MiniCPM demo Space either runs with a deactivated demo key
or no key at all, and needs your own ModelBest (MAP) API key:

    python3 proxy.py --upstream https://api.modelbest.cn/v1 \
        --upstream-key-file .modelbest-key --port 8010

Then point any OpenAI client at http://127.0.0.1:8010/v1.

Standard library only -- no pip install required.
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
# The proxy only serves the 35B-A3B MoE variant (the 1B edge variant is not exposed).
MODELS = ("MiniCPM-V-4.7-35B-A3B",)
DEFAULT_MODEL = "MiniCPM-V-4.7-35B-A3B"
MAX_UPLOAD_BYTES = 100 * 1024 * 1024
VIDEO_EXTENSIONS = {".mp4", ".mkv", ".mov", ".avi", ".flv", ".wmv", ".webm", ".m4v"}

# Official MiniCPM-V 4.7 recommended instruct-mode sampling parameters
# (OpenBMB model card: temperature 0.7, top_p 0.95, top_k 100,
#  min_p 0.0, presence_penalty 0, repetition_penalty 1.03).
DEFAULT_TEMPERATURE = 0.7
DEFAULT_TOP_P = 0.95
DEFAULT_TOP_K = 100
REPETITION_PENALTY = 1.03
MIN_P = 0.0
PRESENCE_PENALTY = 0.0

CONFIG = {
    "space": SPACE_URL,
    "timeout": 660.0,
    "api_key": None,
    "upstream": None,
    "upstream_key": None,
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
        "minicpm-v-4.7-35b": DEFAULT_MODEL,
        "minicpm-v-4.7-35b-a3b": DEFAULT_MODEL,
        # 1B is no longer served: point those requests at 35B-A3B instead.
        "minicpm-v-4.7-1b": DEFAULT_MODEL,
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

    temperature = float(body.get("temperature", DEFAULT_TEMPERATURE))
    top_p = float(body.get("top_p", DEFAULT_TOP_P))
    top_k = int(body.get("top_k", DEFAULT_TOP_K))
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
        # The Space's Gradio /predict signature has exactly 18 inputs and no
        # repetition_penalty parameter, so it cannot be set from here; the
        # Space forwards with its own upstream defaults.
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
# Direct upstream mode (OpenAI-compatible API, no Gradio Space involved)
# --------------------------------------------------------------------------

class UpstreamHTTPError(Exception):
    def __init__(self, code: int, body_text: str) -> None:
        super().__init__(f"Upstream HTTP {code}: {body_text[:200]}")
        self.code = code
        self.body_text = body_text


def direct_content(content: Any) -> Any:
    """Normalize one message content value for the upstream API."""
    if content is None or isinstance(content, str):
        return content or ""
    if not isinstance(content, list):
        raise ValueError("Message content must be a string, an array, or null")

    parts: list[dict] = []
    for part in content:
        if not isinstance(part, dict):
            continue
        kind = part.get("type")
        if kind in ("text", "input_text"):
            text = str(part.get("text", ""))
            if text:
                parts.append({"type": "text", "text": text})
        elif kind in ("image_url", "input_image"):
            image = part.get("image_url") or part.get("image") or {}
            url = image.get("url") if isinstance(image, dict) else image
            if not isinstance(url, str) or not url:
                raise ValueError("image_url part is missing a URL")
            parts.append({"type": "image_url", "image_url": {"url": url}})
        elif kind == "video_url":
            video = part.get("video_url") or {}
            url = video.get("url") if isinstance(video, dict) else video
            if not isinstance(url, str) or not url:
                raise ValueError("video_url part is missing a URL")
            parts.append({"type": "video_url", "video_url": {"url": url}})
        else:
            raise ValueError(f"Unsupported content part type: {kind}")
    return parts or ""


def direct_tool_calls(value: Any) -> list[dict] | None:
    """Validate assistant tool_calls the way the OpenAI API expects them."""
    if value is None:
        return None
    if not isinstance(value, list):
        return None
    calls: list[dict] = []
    for call in value:
        if not isinstance(call, dict) or call.get("type") != "function":
            continue
        function = call.get("function") or {}
        name = function.get("name")
        arguments = function.get("arguments")
        if not isinstance(call.get("id"), str) or not call["id"] or not isinstance(name, str) or not name:
            continue
        if not isinstance(arguments, str):
            arguments = json.dumps(arguments or {}, ensure_ascii=False)
        calls.append({
            "id": call["id"],
            "type": "function",
            "function": {"name": name, "arguments": arguments},
        })
    return calls or None


def direct_messages(messages: list[dict]) -> list[dict]:
    """Pass messages through; system/developer keep their own role (native support)."""
    out: list[dict] = []
    for msg in messages:
        if not isinstance(msg, dict):
            raise ValueError("Each message must be an object")
        role = msg.get("role")
        if role in ("system", "developer"):
            text = text_of(msg.get("content"))
            if text:
                out.append({"role": "system", "content": text})
        elif role == "user":
            item = {"role": "user", "content": direct_content(msg.get("content"))}
            if isinstance(msg.get("name"), str):
                item["name"] = msg["name"]
            out.append(item)
        elif role == "assistant":
            content = msg.get("content")
            item: dict = {"role": "assistant", "content": content if isinstance(content, (str, type(None))) else text_of(content)}
            calls = direct_tool_calls(msg.get("tool_calls"))
            if calls:
                item["tool_calls"] = calls
            out.append(item)
        elif role == "tool":
            item = {
                "role": "tool",
                "tool_call_id": msg.get("tool_call_id"),
                "content": _tool_content(msg.get("content")),
            }
            if isinstance(msg.get("name"), str):
                item["name"] = msg["name"]
            out.append(item)
        else:
            raise ValueError(f"Unsupported message role: {role}")
    return out


def direct_tool_choice(choice: Any, names: set[str]) -> Any:
    choice = normalize_tool_choice(choice)
    if choice.startswith("function:"):
        name = choice[9:]
        if name in names:
            return {"type": "function", "function": {"name": name}}
        return "auto"
    return choice


def build_direct_payload(body: dict) -> tuple[dict, str]:
    """Build an OpenAI-compatible payload for the direct upstream API."""
    messages = body.get("messages")
    if not isinstance(messages, list) or not messages:
        raise ValueError("messages must be a non-empty array")
    model = normalize_model(body.get("model"))

    temperature = max(0.0, min(2.0, float(body.get("temperature", DEFAULT_TEMPERATURE))))
    top_p = max(0.01, min(1.0, float(body.get("top_p", DEFAULT_TOP_P))))
    raw_top_k = int(body.get("top_k", DEFAULT_TOP_K))
    top_k = raw_top_k if raw_top_k > 0 else -1

    max_tokens = body.get("max_completion_tokens", body.get("max_tokens", 1024))
    max_tokens = max(1, min(16384, int(max_tokens)))

    template_kwargs = body.get("chat_template_kwargs") or {}
    thinking = bool(
        body.get("thinking", body.get("enable_thinking", template_kwargs.get("enable_thinking", False)))
    )

    has_video = any(
        isinstance(msg.get("content"), list)
        and any(isinstance(p, dict) and p.get("type") == "video_url" for p in msg["content"])
        for msg in messages
    )
    if body.get("downsample_mode") in (None, "auto"):
        downsample_mode = "16x" if has_video else "4x"
    else:
        downsample_mode = str(body["downsample_mode"])
    mm_processor_kwargs = {"downsample_mode": downsample_mode}
    if body.get("max_slice_nums") is not None:
        mm_processor_kwargs["max_slice_nums"] = max(1, min(64, int(body["max_slice_nums"])))

    # Official recommended sampling; the client may override any of them.
    repetition_penalty = float(body.get("repetition_penalty", REPETITION_PENALTY))
    min_p = float(body.get("min_p", MIN_P))
    presence_penalty = float(body.get("presence_penalty", PRESENCE_PENALTY))

    stream = bool(body.get("stream", False))
    payload: dict = {
        "model": model,
        "messages": direct_messages(messages),
        "stream": stream,
        "max_tokens": max_tokens,
        "temperature": temperature,
        "top_p": top_p,
        "top_k": top_k,
        "repetition_penalty": repetition_penalty,
        "min_p": min_p,
        "presence_penalty": presence_penalty,
        "chat_template_kwargs": {"enable_thinking": thinking},
        "mm_processor_kwargs": mm_processor_kwargs,
    }
    if stream and (body.get("stream_options") or {}).get("include_usage"):
        payload["stream_options"] = {"include_usage": True}

    tools, tool_choice = normalize_tools(body.get("tools"), body.get("tool_choice", "auto"))
    if tools:
        names = {tool["function"]["name"] for tool in tools}
        payload["tools"] = tools
        payload["tool_choice"] = direct_tool_choice(tool_choice, names)

    if os.environ.get("PROXY_DEBUG") == "1":
        print(
            f"[debug] direct model={model} stream={stream} temp={temperature} top_p={top_p} "
            f"top_k={top_k} rep_penalty={repetition_penalty} min_p={min_p} "
            f"presence_penalty={presence_penalty} max_tokens={max_tokens} thinking={thinking} "
            f"tools={len(tools or [])} messages={len(payload['messages'])} downsample={downsample_mode}",
            flush=True,
        )
    return payload, model


def upstream_chat_request(payload: dict) -> Any:
    """POST one request to the direct OpenAI-compatible upstream."""
    headers = {
        "Content-Type": "application/json",
        "User-Agent": "hf-space-openai-proxy/1.0",
        "Authorization": f"Bearer {CONFIG['upstream_key']}",
    }
    if payload.get("stream"):
        headers["Accept"] = "text/event-stream"
    req = urllib.request.Request(
        f"{CONFIG['upstream'].rstrip('/')}/chat/completions",
        data=json.dumps(payload).encode(),
        headers=headers,
        method="POST",
    )
    try:
        return urllib.request.urlopen(req, timeout=CONFIG["timeout"])
    except urllib.error.HTTPError as exc:
        raise UpstreamHTTPError(exc.code, exc.read().decode(errors="replace")) from exc


def upstream_error_payload(exc: UpstreamHTTPError) -> dict:
    """Shape an upstream HTTP error body into an OpenAI-style error response."""
    try:
        parsed = json.loads(exc.body_text)
    except json.JSONDecodeError:
        parsed = None
    if isinstance(parsed, dict) and isinstance(parsed.get("error"), (dict, str)):
        if isinstance(parsed["error"], dict):
            return {"error": dict(parsed["error"])}
        return {"error": {"message": str(parsed["error"])[:2000]}}
    return {
        "error": {
            "message": (exc.body_text or str(exc))[:2000],
            "type": "upstream_error",
        }
    }


def adapt_completion(event: dict, model: str) -> dict:
    """Re-shape one upstream chat.completion into this proxy's response format."""
    choice = (event.get("choices") or [{}])[0]
    message = choice.get("message") or {}
    adapted: dict = {"role": "assistant", "content": message.get("content") or None}
    if message.get("reasoning"):
        adapted["reasoning_content"] = message["reasoning"]
    calls = direct_tool_calls(message.get("tool_calls"))
    if calls:
        adapted["tool_calls"] = calls
    result = {
        "id": event.get("id") or completion_id(),
        "object": "chat.completion",
        "created": event.get("created") or int(time.time()),
        "model": event.get("model") or model,
        "choices": [{
            "index": 0,
            "message": adapted,
            "finish_reason": map_finish(choice.get("finish_reason")),
        }],
    }
    if event.get("usage"):
        result["usage"] = event["usage"]
    return result


def read_upstream_events(response: Any):
    """Yield JSON payloads from an upstream SSE stream; stop at [DONE]."""
    data_lines: list[str] = []
    for raw in response:
        line = raw.decode("utf-8", errors="replace").rstrip("\r\n")
        if line.startswith("event:"):
            continue
        if line.startswith("data:"):
            data_lines.append(line[5:].lstrip())
        elif line == "" and data_lines:
            payload = "\n".join(data_lines)
            data_lines = []
            if payload.strip() == "[DONE]":
                return
            try:
                parsed = json.loads(payload)
            except json.JSONDecodeError:
                continue
            yield parsed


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
            payload = {"status": "ok", "mode": "upstream" if CONFIG["upstream"] else "space"}
            if CONFIG["upstream"]:
                payload["upstream"] = CONFIG["upstream"]
            else:
                payload["space"] = CONFIG["space"]
            self._json(200, payload)
        else:
            self._error(404, "Not found")

    def _upstream_relay(self, response: Any, model: str, stream: bool, include_usage: bool, cid: str) -> None:
        created = int(time.time())
        try:
            if not stream:
                with response:
                    event = json.loads(response.read().decode())
                self._json(200, adapt_completion(event, model))
                return

            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream; charset=utf-8")
            self.send_header("Cache-Control", "no-cache")
            self.send_header("Connection", "close")
            self._cors()
            self.end_headers()
            self.close_connection = True

            def send(payload_dict: dict) -> None:
                self.wfile.write(f"data: {json.dumps(payload_dict, ensure_ascii=False)}\n\n".encode())
                self.wfile.flush()

            send(chunk(model, cid, {"role": "assistant", "content": ""}))

            usage = None
            for event in read_upstream_events(response):
                if event.get("error"):
                    send({"error": {"message": str(event["error"])[:2000], "type": "upstream_error"}})
                    return
                usage = event.get("usage") or usage
                for choice in event.get("choices") or []:
                    delta_in = choice.get("delta") or {}
                    delta: dict = {}
                    if delta_in.get("content"):
                        delta["content"] = delta_in["content"]
                    if delta_in.get("reasoning"):
                        delta["reasoning_content"] = delta_in["reasoning"]
                    if delta_in.get("tool_calls"):
                        delta["tool_calls"] = delta_in["tool_calls"]
                    if delta or choice.get("finish_reason"):
                        out = chunk(model, cid, delta, choice.get("finish_reason"))
                        out["created"] = created
                        out["choices"][0]["index"] = choice.get("index") or 0
                        send(out)

            if include_usage and usage:
                usage_chunk = chunk(model, cid, {}, None)
                usage_chunk["created"] = created
                usage_chunk["choices"] = []
                usage_chunk["usage"] = usage
                send(usage_chunk)
            self.wfile.write(b"data: [DONE]\n\n")
            self.wfile.flush()
        except (BrokenPipeError, ConnectionResetError):
            pass
        except Exception as exc:
            try:
                if stream:
                    self.wfile.write(
                        f'data: {json.dumps({"error": {"message": str(exc)[:2000], "type": "upstream_error"}})}\n\n'.encode()
                    )
                    self.wfile.write(b"data: [DONE]\n\n")
                    self.wfile.flush()
                else:
                    self._error(502, str(exc), "upstream_error")
            except Exception:
                pass
        finally:
            response.close()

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
            stream = bool(body.get("stream", False))
            if CONFIG["upstream"]:
                payload, model = build_direct_payload(body)
            else:
                payload, model = build_payload(body)
        except Exception as exc:
            self._error(400, str(exc))
            return

        include_usage = bool((body.get("stream_options") or {}).get("include_usage"))
        cid = completion_id()

        if CONFIG["upstream"]:
            try:
                response = upstream_chat_request(payload)
            except UpstreamHTTPError as exc:
                self._json(exc.code if 400 <= exc.code < 600 else 502, upstream_error_payload(exc))
                return
            except Exception as exc:
                self._error(502, f"Upstream unavailable: {exc}", "upstream_error")
                return
            self._upstream_relay(response, model, stream, include_usage, cid)
            return

        try:
            response = open_event_stream(payload)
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
    parser.add_argument(
        "--upstream",
        default=None,
        metavar="URL",
        help="Direct mode: OpenAI-compatible upstream base URL, e.g. https://api.modelbest.cn/v1"
             " (skips the Gradio Space entirely)",
    )
    parser.add_argument(
        "--upstream-key",
        default=None,
        help="API key for --upstream (or UPSTREAM_API_KEY / MODELBEST_API_KEY environment variable)",
    )
    parser.add_argument("--upstream-key-file", default=None, help="Read the --upstream key from this file")
    args = parser.parse_args()

    api_key = args.api_key
    if args.api_key_file:
        api_key = Path(args.api_key_file).read_text(encoding="utf-8").strip()

    upstream = args.upstream
    upstream_key = args.upstream_key
    if args.upstream_key_file:
        upstream_key = Path(args.upstream_key_file).read_text(encoding="utf-8").strip()
    if upstream and not upstream_key:
        upstream_key = os.environ.get("UPSTREAM_API_KEY") or os.environ.get("MODELBEST_API_KEY")
    if upstream and not upstream_key:
        sys.exit(
            "--upstream needs an API key: pass --upstream-key/--upstream-key-file or set"
            " UPSTREAM_API_KEY (or MODELBEST_API_KEY)."
        )

    CONFIG.update(
        space=args.space,
        timeout=args.timeout,
        api_key=api_key,
        upstream=upstream,
        upstream_key=upstream_key,
    )
    server = ThreadingHTTPServer((args.host, args.port), Handler)
    server.daemon_threads = True
    mode = "direct upstream" if upstream else "HF Space"
    print(f"OpenAI-compatible endpoint: http://{args.host}:{args.port}/v1  [mode: {mode}]", flush=True)
    print(f"Upstream: {upstream or args.space}", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
