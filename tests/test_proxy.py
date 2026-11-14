#!/usr/bin/env python3
"""Offline tests for proxy.py. Run with: python3 -m unittest discover -s tests"""

from __future__ import annotations

import io
import sys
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
        headers = {"Content-Type": "application/octet-stream", "Content-Length": "4"}

        def read(self, size: int) -> bytes:
            return b"\x89PNG"

        def __enter__(self):
            return self

        def __exit__(self, *args) -> None:
            return None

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
        with mock.patch.object(proxy, "validate_media_url"), \
             mock.patch.object(proxy._MEDIA_OPENER, "open", return_value=self.Response()):
            data, filename, mime = proxy.load_media("https://example.com/photo.png")
        self.assertEqual(data, b"\x89PNG")
        self.assertEqual(mime, "image/png")
        self.assertTrue(filename.endswith(".png"))

    def test_media_fetch_failure_is_a_client_error(self) -> None:
        with mock.patch.object(proxy, "validate_media_url"), \
             mock.patch.object(proxy._MEDIA_OPENER, "open", side_effect=urllib.error.URLError("down")):
            with self.assertRaises(ValueError):
                proxy.load_media("https://example.com/photo.png")

    def test_media_url_is_cached_before_download(self) -> None:
        file_data = {"path": "/tmp/x.png", "orig_name": "x.png", "mime_type": "image/png"}
        with mock.patch.object(proxy, "load_media", return_value=(b"x", "x.png", "image/png")) as load, \
             mock.patch.object(proxy, "upload_bytes", return_value=file_data) as upload:
            first = proxy.media_to_file("https://example.com/x.png")
            second = proxy.media_to_file("https://example.com/x.png")
        self.assertIs(first, file_data)
        self.assertIs(second, file_data)
        load.assert_called_once()
        upload.assert_called_once()

    def test_stale_uploads_clear_both_caches(self) -> None:
        proxy._MEDIA_CACHE["k"] = (0.0, {})
        proxy._UPLOAD_CACHE["k"] = (0.0, {})
        proxy.clear_stale_uploads("File is unavailable. Please upload it again.")
        self.assertEqual(proxy._MEDIA_CACHE, {})
        self.assertEqual(proxy._UPLOAD_CACHE, {})


class UrlSafetyTests(unittest.TestCase):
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
        proxy.validate_media_url("http://8.8.8.8/x.png")

    def test_redirects_are_revalidated(self) -> None:
        request = urllib.request.Request("https://example.com/x.png")
        with self.assertRaises(ValueError):
            proxy._MediaRedirectHandler().redirect_request(
                request, None, 302, "Found", {}, "http://127.0.0.1/x.png"
            )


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

    def test_allow_no_auth_skips_key_file(self) -> None:
        server = mock.Mock()
        with mock.patch.object(
            sys, "argv",
            ["proxy.py", "--port", "0", "--allow-no-auth", "--api-key-file", "/nonexistent/key"],
        ), mock.patch.object(proxy, "Server", return_value=server):
            proxy.main()
        self.assertIsNone(proxy.CONFIG["api_key"])


class PoolTests(unittest.TestCase):
    def test_reuses_idle_connection(self) -> None:
        pool = proxy.ConnectionPool("https://example.com", 10)
        c1 = pool.acquire()
        c1.connect()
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
            conn.connect()
            pool.release(conn)
        for conn in conns:
            conn.close()  # socket gone, _connected is still True
        pool._prune()
        self.assertEqual(pool._created, 0)
        fresh = pool.acquire()
        self.assertEqual(pool._created, 1)


if __name__ == "__main__":
    unittest.main()
