#!/usr/bin/env python3
"""Offline tests for proxy.py. Run with: python3 -m unittest discover -s tests"""

from __future__ import annotations

import hashlib
import http.client
import io
import json
import os
import socket
import sys
import tempfile
import threading
import unittest
import urllib.error
import urllib.request
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import proxy  # noqa: E402


def payload(messages: list[dict], **extra) -> list:
    return proxy.build_payload({"model": proxy.MODEL, "messages": messages, **extra})


class PayloadTests(unittest.TestCase):
    def test_defaults(self) -> None:
        data = payload([{"role": "user", "content": "hi"}])
        self.assertEqual(len(data), 18)
        self.assertEqual(data[0], "hi")
        self.assertEqual(data[1], [])
        self.assertIsNone(data[2])
        self.assertFalse(data[3])
        self.assertEqual(data[4], proxy.DEFAULT_MAX_TOKENS)
        self.assertEqual(data[5:8], [0.7, 0.95, 100])
        self.assertEqual(data[8], 64)
        self.assertEqual(data[9], "Sampling")
        self.assertFalse(data[10])
        self.assertEqual(data[11], 2)
        self.assertEqual(data[12:14], ["4x", 36])
        self.assertIsNone(data[14])
        self.assertEqual(data[15], "auto")
        self.assertIsNone(data[16])
        self.assertEqual(data[17], proxy.MODEL)

    def test_clamps(self) -> None:
        data = payload(
            [{"role": "user", "content": "hi"}],
            max_tokens=99999,
            max_frames=999,
            beam_width=0,
            temperature=9,
            top_p=0,
            top_k=999,
        )
        self.assertEqual(data[4], proxy.MAX_OUTPUT_TOKENS)
        self.assertEqual(data[8], 64)
        self.assertEqual(data[11], 2)
        self.assertEqual(data[5], 2.0)
        self.assertEqual(data[6], 0.01)
        self.assertEqual(data[7], 200)

    def test_minimums(self) -> None:
        data = payload([{"role": "user", "content": "hi"}], max_tokens=0, max_frames=-5, temperature=-1)
        self.assertEqual(data[4], 1)
        self.assertEqual(data[8], 1)
        self.assertEqual(data[5], 0.0)

    def test_system_is_merged_into_user(self) -> None:
        data = payload([
            {"role": "system", "content": "Be terse."},
            {"role": "user", "content": "hi"},
        ])
        self.assertEqual(data[1], [])
        self.assertEqual(data[0], "Be terse.\n\nhi")

    def test_history_and_current_turn(self) -> None:
        data = payload([
            {"role": "user", "content": "one"},
            {"role": "assistant", "content": "two"},
            {"role": "user", "content": "three"},
        ])
        self.assertEqual(data[1], [["one", "two", []]])
        self.assertEqual(data[0], "three")

    def test_assistant_media_is_not_fetched(self) -> None:
        data = payload([
            {"role": "user", "content": "hi"},
            {"role": "assistant", "content": [
                {"type": "text", "text": "ok"},
                {"type": "image_url", "image_url": {"url": "http://127.0.0.1:1/nope"}},
            ]},
            {"role": "user", "content": "next"},
        ])
        self.assertEqual(data[1], [["hi", "ok", []]])

    def test_tool_round_trip(self) -> None:
        call = {
            "id": "call_1",
            "type": "function",
            "function": {"name": "ping", "arguments": "{}"},
        }
        data = payload([
            {"role": "user", "content": "run"},
            {"role": "assistant", "content": None, "tool_calls": [call]},
            {"role": "tool", "tool_call_id": "call_1", "content": "pong"},
        ])
        self.assertEqual(data[1], [])
        self.assertEqual(len(data[16]), 2)
        self.assertEqual(data[16][1]["content"], "pong")

    def test_orphan_tool_result_is_dropped(self) -> None:
        data = payload([
            {"role": "user", "content": "run"},
            {"role": "tool", "tool_call_id": "missing", "content": "pong"},
            {"role": "user", "content": "next"},
        ])
        self.assertEqual(data[1], [["run", "", []]])

    def test_tool_content_parts(self) -> None:
        self.assertEqual(proxy._tool_content([{"type": "text", "text": "a"}, {"type": "text", "text": "b"}]), "ab")
        self.assertEqual(proxy._tool_content({"ok": True}), '{"ok": true}')
        self.assertEqual(proxy._tool_content(None), "")

    def test_tool_parameters_default_to_object(self) -> None:
        tools, choice = proxy.normalize_tools(
            [{"type": "function", "function": {"name": "ping"}}], "required"
        )
        self.assertEqual(tools[0]["function"]["parameters"], {})
        self.assertEqual(choice, "required")

    def test_invalid_values_are_rejected(self) -> None:
        with self.assertRaises(ValueError):
            payload([{"role": "user", "content": "hi"}], model="nope")
        with self.assertRaises(ValueError):
            payload([{"role": "user", "content": "hi"}], downsample_mode="8x")
        with self.assertRaises(ValueError):
            payload([{"role": "user", "content": "hi"}], n=2)
        with self.assertRaises(ValueError):
            payload([{"role": "user", "content": "hi"}], response_format={"type": "json_object"})
        payload([{"role": "user", "content": "hi"}], response_format={"type": "text"})
        with self.assertRaises(ValueError):
            payload([{"role": "assistant", "content": "hi"}])
        with self.assertRaises(ValueError):
            payload([])
        with self.assertRaises(ValueError):
            payload([{"role": "wizard", "content": "hi"}])

    def test_duplicate_tool_ids_are_dropped(self) -> None:
        events = [
            {"role": "assistant", "content": None, "tool_calls": [
                {"id": "same", "type": "function", "function": {"name": "a", "arguments": "{}"}},
                {"id": "same", "type": "function", "function": {"name": "b", "arguments": "{}"}},
            ]},
            {"role": "tool", "tool_call_id": "same", "content": "ok"},
        ]
        clean = proxy.sanitize_tool_events(events)
        self.assertEqual(len(clean), 2)
        self.assertEqual(len(clean[0]["tool_calls"]), 1)
        self.assertEqual(clean[0]["tool_calls"][0]["function"]["name"], "a")

    def test_file_count_cap_is_checked_before_upload(self) -> None:
        fake = {"path": "x", "orig_name": "x.png", "mime_type": "image/png"}
        parts = [{"type": "image_url", "image_url": {"url": f"http://x/{i}.png"}} for i in range(65)]
        with mock.patch.object(proxy, "media_to_file", return_value=fake) as media:
            with self.assertRaises(ValueError):
                payload([{"role": "user", "content": parts}])
        media.assert_not_called()

    def test_data_url_rejects_bad_mime(self) -> None:
        with self.assertRaises(ValueError):
            proxy.load_media("data:image/png\r\nX-Bad: 1;base64,AAAA")
        with self.assertRaises(ValueError):
            proxy.load_media("file:///etc/passwd")

    def test_video_and_image_cannot_mix(self) -> None:
        def fake_media(url: str) -> dict:
            mime = "video/mp4" if url.endswith(".mp4") else "image/png"
            return {"path": url, "orig_name": Path(url).name, "mime_type": mime}

        with mock.patch.object(proxy, "media_to_file", side_effect=fake_media) as media:
            with self.assertRaises(ValueError):
                payload([{"role": "user", "content": [
                    {"type": "image_url", "image_url": {"url": "http://x/a.png"}},
                    {"type": "video_url", "video_url": {"url": "http://x/b.mp4"}},
                ]}])
            with self.assertRaises(ValueError):
                payload([{"role": "user", "content": [
                    {"type": "video_url", "video_url": {"url": "http://x/a.mp4"}},
                    {"type": "video_url", "video_url": {"url": "http://x/b.mp4"}},
                ]}])
        media.assert_not_called()

    def test_video_defaults(self) -> None:
        def fake_media(url: str) -> dict:
            return {"path": url, "orig_name": "clip.mp4", "mime_type": "video/mp4"}

        with mock.patch.object(proxy, "media_to_file", side_effect=fake_media):
            data = payload([{"role": "user", "content": [
                {"type": "video_url", "video_url": {"url": "http://x/clip.mp4"}},
            ]}])
        self.assertEqual(data[12:14], ["16x", 1])


class MediaTests(unittest.TestCase):
    class Response:
        def __init__(self, body: bytes = b"\x89PNG", headers: dict | None = None):
            self._body = body
            self._pos = 0
            self.headers = headers or {"Content-Type": "application/octet-stream",
                                       "Content-Length": str(len(body))}

        def read(self, size: int = -1) -> bytes:
            if size is None or size < 0:
                size = len(self._body) - self._pos
            chunk = self._body[self._pos:self._pos + size]
            self._pos += len(chunk)
            return chunk

        def __enter__(self):
            return self

        def __exit__(self, *args) -> None:
            return None

    class FakeOpener:
        def __init__(self, result=None, side_effect=None):
            self._result = result
            self._side_effect = side_effect
            self.open_calls = 0

        def open(self, req, timeout=None):
            self.open_calls += 1
            if self._side_effect is not None:
                raise self._side_effect
            return self._result

    def setUp(self) -> None:
        with proxy._CACHE_LOCK:
            proxy._UPLOAD_CACHE.clear()
            proxy._MEDIA_CACHE.clear()

    def test_extension_mapping(self) -> None:
        self.assertEqual(proxy.media_extension("video/x-matroska"), ".mkv")
        self.assertEqual(proxy.media_extension("image/jpeg"), ".jpg")
        self.assertEqual(proxy.media_extension("application/octet-stream", "x.webm"), ".webm")
        self.assertEqual(proxy.media_extension("application/octet-stream"), ".bin")

    def test_octet_stream_uses_url_extension_and_correct_suffix(self) -> None:
        opener = self.FakeOpener(result=self.Response())
        with mock.patch.object(proxy, "validate_media_url", return_value="93.184.215.14"), \
             mock.patch.object(proxy, "_pinned_media_opener", return_value=opener):
            data, filename, mime, digest = proxy.load_media("https://example.com/photo.png")
        self.assertEqual(data, b"\x89PNG")
        self.assertEqual(mime, "image/png")
        self.assertTrue(filename.endswith(".png"))
        self.assertEqual(digest, hashlib.sha256(b"\x89PNG").hexdigest())

    def test_media_network_failure_is_upstream_error_and_retried(self) -> None:
        opener = self.FakeOpener(side_effect=urllib.error.URLError("down"))
        with mock.patch.object(proxy, "validate_media_url", return_value="93.184.215.14"), \
             mock.patch.object(proxy, "_pinned_media_opener", return_value=opener), \
             mock.patch.object(proxy.time, "sleep"):
            with self.assertRaises(proxy.MediaFetchError):
                proxy.load_media("https://example.com/photo.png")
        self.assertEqual(opener.open_calls, 3)

    def test_media_http_404_is_client_error_without_retry(self) -> None:
        err = urllib.error.HTTPError("https://example.com/photo.png", 404, "nf", {}, io.BytesIO(b""))
        opener = self.FakeOpener(side_effect=err)
        with mock.patch.object(proxy, "validate_media_url", return_value="93.184.215.14"), \
             mock.patch.object(proxy, "_pinned_media_opener", return_value=opener), \
             mock.patch.object(proxy.time, "sleep"):
            with self.assertRaises(ValueError):
                proxy.load_media("https://example.com/photo.png")
        self.assertEqual(opener.open_calls, 1)

    def test_media_html_body_rejected_before_read(self) -> None:
        class HtmlResponse(self.Response):
            def read(self, size: int = -1) -> bytes:
                raise AssertionError("body must not be read for a rejected content type")

        resp = HtmlResponse(b"<html></html>", {"Content-Type": "text/html", "Content-Length": "13"})
        with mock.patch.object(proxy, "validate_media_url", return_value="93.184.215.14"), \
             mock.patch.object(proxy, "_pinned_media_opener", return_value=self.FakeOpener(result=resp)):
            with self.assertRaises(ValueError):
                proxy.load_media("https://example.com/photo")

    def test_media_url_is_cached_before_download(self) -> None:
        file_data = {"path": "/tmp/x.png", "orig_name": "x.png", "mime_type": "image/png"}
        png = b"\x89PNG\r\n\x1a\nrest"
        with mock.patch.object(proxy, "load_media", return_value=(png, "x.png", "image/png", "d" * 64)) as load, \
             mock.patch.object(proxy, "upload_bytes", return_value=file_data) as upload:
            first = proxy.media_to_file("https://example.com/x.png")
            second = proxy.media_to_file("https://example.com/x.png")
        self.assertEqual(first, file_data)
        self.assertIsNot(first, file_data)  # callers get copies, never the cached object
        self.assertIsNot(first, second)
        load.assert_called_once()
        upload.assert_called_once()

    def test_media_magic_mismatch_rejected_before_upload(self) -> None:
        with mock.patch.object(proxy, "load_media", return_value=(b"not-a-png", "x.png", "image/png", "d" * 64)), \
             mock.patch.object(proxy, "upload_bytes") as upload:
            with self.assertRaises(ValueError):
                proxy.media_to_file("https://example.com/x.png")
        upload.assert_not_called()

    def test_stale_uploads_clear_both_caches(self) -> None:
        proxy._MEDIA_CACHE["k"] = (0.0, {})
        proxy._UPLOAD_CACHE["k"] = (0.0, {})
        proxy.clear_stale_uploads("File is unavailable. Please upload it again.")
        self.assertEqual(proxy._MEDIA_CACHE, {})
        self.assertEqual(proxy._UPLOAD_CACHE, {})


class UrlSafetyTests(unittest.TestCase):
    def setUp(self) -> None:
        def fake_getaddrinfo(host, port, *args, **kwargs):
            return [(socket.AF_INET, socket.SOCK_STREAM, 6, "", (host, port))]

        patcher = mock.patch.object(proxy.socket, "getaddrinfo", side_effect=fake_getaddrinfo)
        patcher.start()
        self.addCleanup(patcher.stop)

    def test_private_targets_are_rejected(self) -> None:
        urls = [
            "http://127.0.0.1/x.png",
            "http://10.0.0.1/x.png",
            "http://169.254.169.254/latest/meta-data",
            "http://[::1]/x.png",
            "http://0.0.0.0/x.png",
        ]
        for url in urls:
            with self.assertRaises(ValueError, msg=url):
                proxy.validate_media_url(url)

    def test_scheme_and_credentials_are_rejected(self) -> None:
        with self.assertRaises(ValueError):
            proxy.validate_media_url("file:///etc/passwd")
        with self.assertRaises(ValueError):
            proxy.validate_media_url("http://user:pass@8.8.8.8/x.png")

    def test_public_literal_is_allowed(self) -> None:
        self.assertEqual(proxy.validate_media_url("http://8.8.8.8/x.png"), "8.8.8.8")

    def test_nonstandard_port_rejected(self) -> None:
        with self.assertRaises(ValueError):
            proxy.validate_media_url("http://8.8.8.8:8080/x.png")

    def test_nat64_embedding_private_ipv4_rejected(self) -> None:
        with self.assertRaises(ValueError):
            proxy.validate_media_url("http://[64:ff9b::7f00:1]/x.png")

    def test_redirects_are_revalidated(self) -> None:
        opener = proxy._pinned_media_opener("https://example.com/x.png", "93.184.215.14")
        handler = next(h for h in opener.handlers if isinstance(h, urllib.request.HTTPRedirectHandler))
        request = urllib.request.Request("https://example.com/x.png")
        with self.assertRaises(ValueError):
            handler.redirect_request(request, None, 302, "Found", {}, "http://127.0.0.1/x.png")


class RetryTests(unittest.TestCase):
    def test_retries_until_success(self) -> None:
        calls: list[int] = []

        def flaky() -> str:
            calls.append(1)
            if len(calls) < 3:
                raise urllib.error.URLError(ConnectionResetError("reset"))
            return "ok"

        with mock.patch.object(proxy.time, "sleep") as sleep:
            self.assertEqual(proxy._retrying(flaky), "ok")
        self.assertEqual(len(calls), 3)
        self.assertEqual(sleep.call_count, 2)

    def test_retry_after_header_honored(self) -> None:
        err = urllib.error.HTTPError("https://x", 503, "busy", {"Retry-After": "7"}, io.BytesIO(b""))
        calls: list[int] = []

        def flaky() -> str:
            calls.append(1)
            if len(calls) == 1:
                raise err
            return "ok"

        with mock.patch.object(proxy.time, "sleep") as sleep:
            self.assertEqual(proxy._retrying(flaky), "ok")
        self.assertGreaterEqual(sleep.call_args[0][0], 7.0)

    def test_no_retry_after_post_sent(self) -> None:
        sent = [True]

        def fail() -> str:
            raise ConnectionResetError("reset after send")

        with mock.patch.object(proxy.time, "sleep") as sleep:
            with self.assertRaises(ConnectionResetError):
                proxy._retrying(fail, sent_flag=sent)
        sleep.assert_not_called()

    def test_gives_up_after_configured_attempts(self) -> None:
        calls: list[int] = []

        def fail() -> None:
            calls.append(1)
            raise urllib.error.URLError("down")

        with mock.patch.object(proxy.time, "sleep"):
            with self.assertRaises(urllib.error.URLError):
                proxy._retrying(fail)
        self.assertEqual(len(calls), proxy.RETRY_ATTEMPTS)
        self.assertEqual(proxy.RETRY_ATTEMPTS, 6)


class EventTests(unittest.TestCase):
    def test_sse_parsing(self) -> None:
        raw = [
            b"event: generating\n",
            b'data: [{"content": "he"}]\n',
            b"\n",
            b'data: [{"content": "hello"}]\n',
            b"\n",
            b"event: complete\n",
            b'data: [{"content": "hello", "finish_reason": "stop"}]\n',
            b"\n",
        ]
        events = list(proxy.read_events(iter(raw)))
        self.assertEqual(events[0], ("generating", [{"content": "he"}]))
        self.assertEqual(events[1][0], "message")
        self.assertEqual(events[2][0], "complete")

    def test_trailing_event_without_blank_line(self) -> None:
        events = list(proxy.read_events(iter([b"data: [1]\n"])))
        self.assertEqual(events, [("message", [1])])

    def test_map_finish(self) -> None:
        self.assertEqual(proxy.map_finish("length"), "length")
        self.assertEqual(proxy.map_finish("tool_calls"), "tool_calls")
        self.assertEqual(proxy.map_finish("weird"), "stop")
        self.assertEqual(proxy.map_finish(None), "stop")

    def test_completion_shape(self) -> None:
        result = proxy.build_completion({
            "content": "hi",
            "reasoning": "why",
            "tool_calls": [{"id": "x"}],
            "finish_reason": "tool_calls",
            "usage": {"total_tokens": 3},
        })
        message = result["choices"][0]["message"]
        self.assertEqual(message["content"], "hi")
        self.assertEqual(message["reasoning_content"], "why")
        self.assertEqual(result["choices"][0]["finish_reason"], "tool_calls")
        self.assertEqual(result["usage"]["total_tokens"], 3)

    def test_completion_forces_tool_calls_finish(self) -> None:
        result = proxy.build_completion({
            "content": None,
            "tool_calls": [{"id": "x"}],
            "finish_reason": "stop",
        })
        self.assertEqual(result["choices"][0]["finish_reason"], "tool_calls")


class ErrorTests(unittest.TestCase):
    def http_error(self, code: int) -> urllib.error.HTTPError:
        exc = urllib.error.HTTPError("http://space", code, "err", {}, io.BytesIO(b"detail"))
        self.addCleanup(exc.close)
        return exc

    def test_mapping(self) -> None:
        self.assertEqual(proxy.space_error(self.http_error(400))[0], 400)
        self.assertEqual(proxy.space_error(self.http_error(422))[0], 400)
        self.assertEqual(proxy.space_error(self.http_error(429))[0], 429)
        self.assertEqual(proxy.space_error(self.http_error(401))[0], 502)
        self.assertEqual(proxy.space_error(self.http_error(500))[0], 503)
        self.assertEqual(proxy.space_error(self.http_error(408))[0], 504)
        self.assertEqual(proxy.space_error(TimeoutError("slow"))[0], 504)
        self.assertEqual(proxy.space_error(urllib.error.URLError("down"))[0], 503)

    def test_space_error_event_mapping(self) -> None:
        # The Space reports an `error` SSE event; the message text determines
        # the HTTP status the client sees.
        self.assertEqual(
            proxy.space_error(proxy.SpaceError("Inference API HTTP 400: bad input"))[0],
            400,
        )
        self.assertEqual(
            proxy.space_error(proxy.SpaceError("Model must be one of: ..."))[0],
            400,
        )
        self.assertEqual(
            proxy.space_error(proxy.SpaceError("queue is full, retry later"))[0],
            429,
        )
        self.assertEqual(
            proxy.space_error(proxy.SpaceError("internal error"))[0],
            502,
        )


class CliTests(unittest.TestCase):
    def setUp(self) -> None:
        self._config = dict(proxy.CONFIG)

    def tearDown(self) -> None:
        proxy.CONFIG.clear()
        proxy.CONFIG.update(self._config)

    def test_requires_api_key_by_default(self) -> None:
        with mock.patch.object(sys, "argv", ["proxy.py", "--port", "0"]), \
             mock.patch("sys.stderr", new=io.StringIO()), \
             self.assertRaises(SystemExit) as ctx:
            proxy.main()
        self.assertEqual(ctx.exception.code, 2)

    def test_allow_no_auth_is_explicit(self) -> None:
        server = mock.Mock()
        with mock.patch.object(sys, "argv", ["proxy.py", "--port", "0", "--allow-no-auth"]), \
             mock.patch.object(proxy, "Server", return_value=server):
            proxy.main()
        self.assertIsNone(proxy.CONFIG["api_key"])
        server.serve_forever.assert_called_once()

    def test_cors_origin_is_optional(self) -> None:
        server = mock.Mock()
        with mock.patch.object(
            sys, "argv",
            ["proxy.py", "--port", "0", "--allow-no-auth", "--cors-origin", "http://localhost:3000"],
        ), mock.patch.object(proxy, "Server", return_value=server):
            proxy.main()
        self.assertEqual(proxy.CONFIG["cors_origin"], "http://localhost:3000")

    def test_allow_no_auth_combined_with_key_flags_rejected(self) -> None:
        with mock.patch.object(
            sys, "argv",
            ["proxy.py", "--port", "0", "--allow-no-auth", "--api-key-file", "/nonexistent/key"],
        ), mock.patch("sys.stderr", new=io.StringIO()):
            with self.assertRaises(SystemExit) as ctx:
                proxy.main()
        self.assertEqual(ctx.exception.code, 2)

    def test_short_api_key_rejected(self) -> None:
        with mock.patch.object(
            sys, "argv", ["proxy.py", "--port", "0", "--api-key", "too-short"],
        ), mock.patch("sys.stderr", new=io.StringIO()):
            with self.assertRaises(SystemExit) as ctx:
                proxy.main()
        self.assertEqual(ctx.exception.code, 2)

    def test_loose_key_file_permissions_rejected(self) -> None:
        with tempfile.NamedTemporaryFile("w", delete=False) as fh:
            fh.write("sk-local-" + "x" * 24 + "\n")
            path = fh.name
        self.addCleanup(os.unlink, path)
        os.chmod(path, 0o644)
        with mock.patch.object(
            sys, "argv", ["proxy.py", "--port", "0", "--api-key-file", path],
        ), mock.patch("sys.stderr", new=io.StringIO()):
            with self.assertRaises(SystemExit) as ctx:
                proxy.main()
        self.assertEqual(ctx.exception.code, 2)

    def test_default_max_tokens_out_of_range_rejected(self) -> None:
        with mock.patch.object(
            sys, "argv",
            ["proxy.py", "--port", "0", "--allow-no-auth", "--default-max-tokens", "99999"],
        ), mock.patch("sys.stderr", new=io.StringIO()):
            with self.assertRaises(SystemExit) as ctx:
                proxy.main()
        self.assertEqual(ctx.exception.code, 2)


class PoolTests(unittest.TestCase):
    def _fake_connect(self, conn) -> None:
        # Offline stand-in for a live TLS socket: a socketpair peer with no
        # data pending reads as a live idle connection to the pool prune.
        local, peer = socket.socketpair()
        conn.sock = local
        self.addCleanup(peer.close)
        self.addCleanup(local.close)

    def test_reuses_idle_connection(self) -> None:
        pool = proxy.ConnectionPool("https://example.com", 10)
        c1 = pool.acquire()
        self._fake_connect(c1)
        pool.release(c1)
        c2 = pool.acquire()
        self.assertIs(c1, c2)
        self.assertEqual(pool._created, 1)

    def test_caps_total_connections(self) -> None:
        pool = proxy.ConnectionPool("https://example.com", 10)
        acquired = [pool.acquire() for _ in range(proxy.POOL_SIZE)]
        self.assertEqual(pool._created, proxy.POOL_SIZE)
        for conn in acquired:
            pool.release(conn)

    def test_close_all_closes_idle(self) -> None:
        pool = proxy.ConnectionPool("https://example.com", 10)
        c1 = pool.acquire()
        pool.release(c1)
        pool.close_all()
        self.assertTrue(pool._idle.empty())

    def test_recovers_when_all_connections_go_stale(self) -> None:
        # Reproduces the deadlock: every pooled connection goes stale (server
        # closed them while idle), so acquire() must open a fresh one instead
        # of spinning forever waiting for a release.
        pool = proxy.ConnectionPool("https://example.com", 10)
        conns = [pool.acquire() for _ in range(proxy.POOL_SIZE)]
        for conn in conns:
            pool.release(conn)
        for conn in conns:
            conn.close()  # server closed them while idle
            conn._used = 0.0  # idle timeout has also elapsed
        fresh = pool.acquire()
        self.assertIsNotNone(fresh)
        self.assertEqual(pool._created, 1)

    def test_discard_frees_a_slot(self) -> None:
        pool = proxy.ConnectionPool("https://example.com", 10)
        conn = pool.acquire()
        pool.discard(conn)
        self.assertEqual(pool._created, 0)
        conn2 = pool.acquire()
        self.assertEqual(pool._created, 1)

    def test_prune_drops_used_connections_whose_socket_is_gone(self) -> None:
        # A connection that was connected, released, then had its socket torn
        # down (Space restart / idle close) must be pruned and replaced.
        pool = proxy.ConnectionPool("https://example.com", 10)
        conns = [pool.acquire() for _ in range(proxy.POOL_SIZE)]
        for conn in conns:
            self._fake_connect(conn)
            pool.release(conn)
        for conn in conns:
            conn.close()  # socket gone, _connected is still True
        pool._prune()
        self.assertEqual(pool._created, 0)
        fresh = pool.acquire()
        self.assertEqual(pool._created, 1)


class AuditFixTests(unittest.TestCase):
    def test_none_text_parts_do_not_leak_as_string(self) -> None:
        parts = [{"type": "text", "text": None}, {"type": "text", "text": "hi"}]
        self.assertEqual(proxy.text_of(parts), "hi")
        data = payload([{"role": "user", "content": parts}])
        self.assertEqual(data[0], "hi")

    def test_non_object_message_rejected(self) -> None:
        with self.assertRaises(ValueError):
            payload(["hello"])

    def test_invalid_numeric_parameters_rejected_cleanly(self) -> None:
        with self.assertRaises(ValueError):
            payload([{"role": "user", "content": "hi"}], temperature=["hot"])
        with self.assertRaises(ValueError):
            payload([{"role": "user", "content": "hi"}], max_tokens=float("inf"))

    def test_malformed_tools_and_choice_ignored_safely(self) -> None:
        data = payload(
            [{"role": "user", "content": "hi"}],
            tools=[{"type": "function", "function": "not-a-dict"}],
            tool_choice={"type": "function", "function": "not-a-dict"},
        )
        self.assertIsNone(data[14])
        self.assertEqual(data[15], "auto")

    def test_non_dict_template_kwargs_ignored(self) -> None:
        data = payload([{"role": "user", "content": "hi"}], chat_template_kwargs=["x"])
        self.assertFalse(data[3])

    def test_double_assistant_messages_preserved(self) -> None:
        data = payload([
            {"role": "user", "content": "q"},
            {"role": "assistant", "content": "PERTAMA"},
            {"role": "assistant", "content": "KEDUA"},
            {"role": "user", "content": "next"},
        ])
        self.assertIn("PERTAMA", data[1][0][1])
        self.assertIn("KEDUA", data[1][0][1])

    def test_incomplete_history_tool_block_filled(self) -> None:
        call = {"id": "c1", "type": "function",
                "function": {"name": "ping", "arguments": "{}"}}
        data = payload([
            {"role": "user", "content": "q"},
            {"role": "assistant", "content": "calling ping", "tool_calls": [call]},
            {"role": "user", "content": "next"},
        ])
        tools = data[1][0][3]
        self.assertEqual(tools[0]["tool_calls"][0]["function"]["name"], "ping")
        self.assertEqual(tools[1]["content"], proxy.MISSING_TOOL_RESULT)

    def test_incomplete_trailing_tool_block_still_dropped(self) -> None:
        call = {"id": "c1", "type": "function",
                "function": {"name": "ping", "arguments": "{}"}}
        data = payload([
            {"role": "user", "content": "run"},
            {"role": "assistant", "content": None, "tool_calls": [call]},
        ])
        self.assertIsNone(data[16])

    def test_space_timeout_error_maps_to_504(self) -> None:
        status, _, _ = proxy.space_error(proxy.SpaceError("OpenAI API unavailable: timed out"))
        self.assertEqual(status, 504)

    def test_read_final_snapshot_success_and_stale(self) -> None:
        ok = iter([
            b'data: [{"content":"hi","finish_reason":"stop"}]\n', b"\n",
            b"event: complete\n",
            b'data: [{"content":"hi","finish_reason":"stop"}]\n', b"\n",
        ])
        self.assertEqual(proxy.read_final_snapshot(ok)["content"], "hi")
        stale = iter([
            b"event: error\n",
            b'data: "File is unavailable. Please upload it again."\n', b"\n",
        ])
        with self.assertRaises(proxy.SpaceError) as ctx:
            proxy.read_final_snapshot(stale)
        self.assertTrue(ctx.exception.stale_uploads)

    def test_invalid_space_rejected_at_startup(self) -> None:
        with mock.patch.object(sys, "argv", ["proxy.py", "--port", "0", "--allow-no-auth", "--space", "ftp://x"]):
            with mock.patch("sys.stderr", new=io.StringIO()):
                with self.assertRaises(SystemExit) as ctx:
                    proxy.main()
        self.assertEqual(ctx.exception.code, 2)

    def test_clear_stale_uploads_reports_what_it_did(self) -> None:
        self.assertFalse(proxy.clear_stale_uploads("some other error"))
        self.assertTrue(proxy.clear_stale_uploads("File is unavailable. Please upload it again."))


class FakePoolTests(unittest.TestCase):
    class FakeResp:
        def __init__(self, status=200, body=b"{}"):
            self.status = status
            self._body = body
            self.headers = {}

        def read(self, n=-1):
            return self._body if n is None or n < 0 else self._body[:n]

    class FakeConn:
        def __init__(self, status=200, body=b"{}", request_error=None, send_error=None):
            self._status = status
            self._body = body
            self._request_error = request_error
            self._send_error = send_error
            self.sent: list[bytes] = []

        def request(self, method, url, body=None, headers=None):
            if self._request_error:
                raise self._request_error

        def putrequest(self, method, url):
            pass

        def putheader(self, *args):
            pass

        def endheaders(self):
            pass

        def send(self, data):
            if self._send_error:
                raise self._send_error
            self.sent.append(data)

        def getresponse(self):
            return FakePoolTests.FakeResp(self._status, self._body)

    class FakePool:
        def __init__(self, conn):
            self._conn = conn
            self.released = 0
            self.discarded = 0

        def acquire(self):
            return self._conn

        def release(self, conn):
            self.released += 1

        def discard(self, conn):
            self.discarded += 1

    def setUp(self) -> None:
        with proxy._CACHE_LOCK:
            proxy._UPLOAD_CACHE.clear()
            proxy._MEDIA_CACHE.clear()

    def test_http_json_success_releases_once(self) -> None:
        pool = self.FakePool(self.FakeConn(body=b'{"ok": 1}'))
        with mock.patch.object(proxy, "_pool_for", return_value=pool):
            self.assertEqual(proxy._http_json("https://x", {"a": 1}), {"ok": 1})
        self.assertEqual((pool.released, pool.discarded), (1, 0))

    def test_http_json_http_error_releases_once(self) -> None:
        pool = self.FakePool(self.FakeConn(status=500, body=b"boom"))
        with mock.patch.object(proxy, "_pool_for", return_value=pool):
            with self.assertRaises(urllib.error.HTTPError):
                proxy._http_json("https://x", {"a": 1})
        self.assertEqual((pool.released, pool.discarded), (1, 0))

    def test_http_json_io_error_discards_once(self) -> None:
        pool = self.FakePool(self.FakeConn(request_error=ConnectionResetError("reset")))
        with mock.patch.object(proxy, "_pool_for", return_value=pool):
            with self.assertRaises(ConnectionResetError):
                proxy._http_json("https://x", {"a": 1})
        self.assertEqual((pool.released, pool.discarded), (0, 1))

    def test_upload_success_releases_once(self) -> None:
        # Regression: the success return used to skip pool.release entirely,
        # leaking one pool slot per successful upload until deadlock.
        conn = self.FakeConn(body=b'["/tmp/x.png"]')
        pool = self.FakePool(conn)
        with mock.patch.object(proxy, "_pool_for", return_value=pool):
            result = proxy.upload_bytes(b"data-bytes", "x.png", "image/png")
        self.assertEqual(result["path"], "/tmp/x.png")
        self.assertEqual((pool.released, pool.discarded), (1, 0))
        self.assertIn(b"data-bytes", b"".join(conn.sent))

    def test_upload_io_error_after_send_not_retried(self) -> None:
        conn = self.FakeConn(send_error=ConnectionResetError("reset"))
        pool = self.FakePool(conn)
        with mock.patch.object(proxy, "_pool_for", return_value=pool):
            with self.assertRaises(ConnectionResetError):
                proxy.upload_bytes(b"data-bytes", "y.png", "image/png")
        self.assertEqual((pool.released, pool.discarded), (0, 1))

    def test_weighted_semaphore(self) -> None:
        sem = proxy.WeightedSemaphore(8)
        self.assertTrue(sem.acquire(8))
        self.assertFalse(sem.acquire(1))
        sem.release(8)
        self.assertTrue(sem.acquire(3))
        sem.release(99)  # release clamps to capacity and never goes negative
        self.assertTrue(sem.acquire(8))

    def test_pool_connect_uses_scheme(self) -> None:
        http_pool = proxy.ConnectionPool("http://127.0.0.1:9", 10)
        conn = http_pool._connect()
        self.assertIs(type(conn), http.client.HTTPConnection)
        http_pool.discard(conn)
        https_pool = proxy.ConnectionPool("https://example.com", 10)
        conn = https_pool._connect()
        self.assertIs(type(conn), http.client.HTTPSConnection)
        https_pool.discard(conn)

    def test_pool_acquire_times_out(self) -> None:
        pool = proxy.ConnectionPool("https://example.com", 10)
        conns = [pool.acquire() for _ in range(proxy.POOL_SIZE)]
        try:
            with self.assertRaises(TimeoutError):
                pool.acquire(timeout=0.2)
        finally:
            for conn in conns:
                pool.discard(conn)

    def test_thread_cap_rejects_when_full(self) -> None:
        server = object.__new__(proxy.Server)
        server._thread_slots = threading.BoundedSemaphore(0)

        class FakeRequest:
            closed = False

            def close(self):
                self.closed = True

        req = FakeRequest()
        server.process_request(req, ("127.0.0.1", 1))
        self.assertTrue(req.closed)


class HandlerTests(unittest.TestCase):
    def setUp(self) -> None:
        self._config = dict(proxy.CONFIG)
        proxy.CONFIG.update(api_key="test-key", cors_origin=None)
        self.server = proxy.Server(("127.0.0.1", 0), proxy.Handler)
        self.port = self.server.server_address[1]
        self.thread = threading.Thread(target=lambda: self.server.serve_forever(poll_interval=0.05), daemon=True)
        self.thread.start()

    def tearDown(self) -> None:
        self.server.shutdown()
        self.server.server_close()
        self.thread.join(timeout=5)
        proxy.CONFIG.clear()
        proxy.CONFIG.update(self._config)

    def request(self, method: str, path: str, body: str | None = None, headers: dict | None = None):
        conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=10)
        try:
            conn.request(method, path, body=body, headers=headers or {})
            resp = conn.getresponse()
            return resp.status, resp.getheaders(), resp.read()
        finally:
            conn.close()

    def test_models_requires_auth(self) -> None:
        status, _, _ = self.request("GET", "/v1/models")
        self.assertEqual(status, 401)
        status, _, raw = self.request("GET", "/v1/models", headers={"Authorization": "Bearer test-key"})
        self.assertEqual(status, 200)
        self.assertEqual(json.loads(raw)["data"][0]["id"], proxy.MODEL)

    def test_query_strings_and_health_fields(self) -> None:
        status, _, raw = self.request("GET", "/v1/models?x=1", headers={"Authorization": "Bearer test-key"})
        self.assertEqual(status, 200)
        status, _, raw = self.request("GET", "/health?probe=1")
        self.assertEqual(status, 200)
        self.assertEqual(json.loads(raw), {"status": "ok"})  # unauthenticated: minimum only
        status, _, raw = self.request("GET", "/health?probe=1",
                                      headers={"Authorization": "Bearer test-key"})
        self.assertEqual(status, 200)
        health = json.loads(raw)
        self.assertEqual(health["version"], proxy.PROXY_VERSION)
        self.assertGreaterEqual(health["uptime_seconds"], 0)
        self.assertEqual(health["auth"], "required")
        self.assertIn("pool", health)
        self.assertIn("active_requests", health)

    def test_head_health_has_headers_but_no_body(self) -> None:
        status, headers, raw = self.request("HEAD", "/health")
        self.assertEqual(status, 200)
        self.assertEqual(raw, b"")
        lengths = [v for k, v in headers if k.lower() == "content-length"]
        self.assertTrue(lengths and int(lengths[0]) > 0)

    def test_post_with_foreign_origin_rejected(self) -> None:
        status, _, _ = self.request(
            "POST", "/v1/chat/completions", body="{}",
            headers={"Authorization": "Bearer test-key", "Content-Type": "application/json",
                     "Origin": "https://evil.example"})
        self.assertEqual(status, 403)

    def test_post_with_wrong_content_type_rejected(self) -> None:
        status, _, _ = self.request(
            "POST", "/v1/chat/completions", body="{}",
            headers={"Authorization": "Bearer test-key", "Content-Type": "text/plain"})
        self.assertEqual(status, 400)

    def test_put_is_json_405(self) -> None:
        status, _, raw = self.request("PUT", "/v1/chat/completions", body="{}",
                                      headers={"Content-Type": "application/json"})
        self.assertEqual(status, 405)
        self.assertEqual(json.loads(raw)["error"]["type"], "invalid_request_error")

    def _fake_stream_response(self, lines):
        class FakeResponse:
            def __init__(self, raw_lines):
                self._lines = iter(raw_lines)
                self.event_id = "evt-test"

            def __iter__(self):
                return self._lines

            def close(self):
                pass

        return FakeResponse(lines)

    def test_streaming_stale_first_event_retried_before_headers(self) -> None:
        stale = self._fake_stream_response([
            b"event: error\n",
            b'data: "File is unavailable. Please upload it again."\n', b"\n",
        ])
        recovered = self._fake_stream_response([
            b'data: [{"content":"hel","finish_reason":null}]\n', b"\n",
            b"event: complete\n",
            b'data: [{"content":"hello","finish_reason":"stop"}]\n', b"\n",
        ])
        body = json.dumps({"model": proxy.MODEL, "stream": True,
                           "messages": [{"role": "user", "content": "hi"}]})
        headers = {"Authorization": "Bearer test-key", "Content-Type": "application/json"}
        with mock.patch.object(proxy, "open_event_stream", side_effect=[stale, recovered]) as opened:
            status, _, raw = self.request("POST", "/v1/chat/completions", body=body, headers=headers)
        self.assertEqual(status, 200)
        self.assertEqual(opened.call_count, 2)
        self.assertIn(b'"hel"', raw)  # deltas, not one contiguous string
        self.assertIn(b'"lo"', raw)
        self.assertIn(b"[DONE]", raw)

    def test_streaming_first_error_event_is_http_status(self) -> None:
        bad = self._fake_stream_response([
            b"event: error\n",
            b'data: "Inference API HTTP 400: bad input"\n', b"\n",
        ])
        body = json.dumps({"model": proxy.MODEL, "stream": True,
                           "messages": [{"role": "user", "content": "hi"}]})
        headers = {"Authorization": "Bearer test-key", "Content-Type": "application/json"}
        with mock.patch.object(proxy, "open_event_stream", side_effect=[bad]):
            status, _, raw = self.request("POST", "/v1/chat/completions", body=body, headers=headers)
        self.assertEqual(status, 400)
        self.assertIn(b"bad input", raw)

    def test_stale_upload_retried_once_nonstreaming(self) -> None:
        class FakeResponse:
            def __init__(self, lines):
                self._lines = iter(lines)
                self.closed = False

            def __iter__(self):
                return self._lines

            def close(self):
                self.closed = True

        stale = FakeResponse([
            b"event: error\n",
            b'data: "File is unavailable. Please upload it again."\n', b"\n",
        ])
        recovered = FakeResponse([
            b'data: [{"content":"recovered","finish_reason":"stop"}]\n', b"\n",
            b"event: complete\n",
            b'data: [{"content":"recovered","finish_reason":"stop"}]\n', b"\n",
        ])
        body = json.dumps({"model": proxy.MODEL, "messages": [{"role": "user", "content": "hi"}]})
        with mock.patch.object(proxy, "open_event_stream", side_effect=[stale, recovered]) as opened:
            status, _, raw = self.request(
                "POST", "/v1/chat/completions", body=body,
                headers={"Authorization": "Bearer test-key", "Content-Type": "application/json"})
        self.assertEqual(status, 200)
        self.assertEqual(opened.call_count, 2)
        self.assertEqual(json.loads(raw)["choices"][0]["message"]["content"], "recovered")


class LongContextTests(unittest.TestCase):
    def test_oversized_current_message_is_split_without_loss(self) -> None:
        text = "NEEDLE-START " + "x" * 1_000_000
        data = payload([{"role": "user", "content": text}])
        chunks = [turn[0] for turn in data[1]] + [data[0]]
        self.assertEqual("".join(chunks), text)
        self.assertGreater(len(chunks), 2)
        for chunk in chunks:
            self.assertLessEqual(len(chunk.encode()), proxy.MAX_MESSAGE_BYTES)
        self.assertTrue(chunks[0].startswith("NEEDLE-START "))

    def test_message_at_limit_is_not_split(self) -> None:
        data = payload([{"role": "user", "content": "x" * proxy.MAX_MESSAGE_BYTES}])
        self.assertEqual(data[1], [])
        self.assertEqual(len(data[0]), proxy.MAX_MESSAGE_BYTES)

    def test_split_preserves_multibyte_boundaries(self) -> None:
        text = "é" * 300_000
        chunks = proxy._split_message_bytes(text)
        self.assertEqual("".join(chunks), text)
        for chunk in chunks:
            self.assertLessEqual(len(chunk.encode()), proxy.MAX_MESSAGE_BYTES)

    def test_max_tokens_clamped_to_fit_context(self) -> None:
        data = payload([{"role": "user", "content": "x" * 700_000}])
        self.assertLess(data[4], proxy.MAX_OUTPUT_TOKENS)
        self.assertGreater(data[4], 10000)

    def test_clamp_floor_and_explicit_small_max_tokens(self) -> None:
        huge = [{"role": "user", "content": "x" * 900_000}]
        self.assertEqual(payload(huge)[4], proxy.MIN_OUTPUT_TOKENS)
        self.assertEqual(payload(huge, max_tokens=96)[4], 96)

    def test_tool_result_truncated_in_middle(self) -> None:
        result = proxy._tool_content("a" * 150_000 + "b" * 150_000)
        self.assertLessEqual(len(result.encode()), proxy.MAX_TOOL_RESULT_BYTES)
        self.assertIn("omitted middle", result)
        self.assertTrue(result.startswith("a"))
        self.assertTrue(result.endswith("b"))

    def test_huge_tool_result_truncated_in_payload(self) -> None:
        call = {"id": "call_1", "type": "function",
                "function": {"name": "ping", "arguments": "{}"}}
        data = payload([
            {"role": "user", "content": "run"},
            {"role": "assistant", "content": None, "tool_calls": [call]},
            {"role": "tool", "tool_call_id": "call_1", "content": "x" * 300_000},
        ])
        content = data[16][1]["content"]
        self.assertLessEqual(len(content.encode()), proxy.MAX_TOOL_RESULT_BYTES)

    def test_payload_stats_counts_files(self) -> None:
        fake = {"path": "x.png", "orig_name": "x.png", "mime_type": "image/png"}
        plain = proxy.payload_stats(["hi", [], None])
        with_files = proxy.payload_stats(["hi", [["u", "a", [fake, fake]]], [fake]])
        self.assertGreater(plain[1], 0)
        self.assertGreaterEqual(with_files[1] - plain[1], 3 * proxy.IMAGE_TOKEN_ESTIMATE)

    def test_moderation_error_mapped_cleanly(self) -> None:
        message = ('Inference API HTTP 400: {"error":{"code":"moderation_invalid_input",'
                   '"message":"content too long","type":"invalid_request_error"}}')
        status, text, kind = proxy.space_error(proxy.SpaceError(message))
        self.assertEqual(status, 400)
        self.assertIn("too long for the upstream safety check", text)
        self.assertEqual(kind, "invalid_request_error")

    def test_context_error_mapped_cleanly(self) -> None:
        message = ('Inference API HTTP 400: {"error":{"message":"This model\'s maximum context '
                   'length is 262144 tokens. However, you requested 16384 output tokens",'
                   '"type":"BadRequestError","code":400}}')
        status, text, kind = proxy.space_error(proxy.SpaceError(message))
        self.assertEqual(status, 400)
        self.assertTrue(text.startswith("Context window exceeded:"))
        self.assertIn("262144", text)
        self.assertEqual(kind, "invalid_request_error")

    def test_generic_400_detail_is_cleaned(self) -> None:
        message = 'Inference API HTTP 400: {"error":{"code":"x","message":"bad input here"}}'
        status, text, _ = proxy.space_error(proxy.SpaceError(message))
        self.assertEqual((status, text), (400, "bad input here"))


if __name__ == "__main__":
    unittest.main()
