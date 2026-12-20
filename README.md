# OpenAI-compatible proxy for MiniCPM-V 4.7 (35B-A3B)

A local OpenAI-compatible endpoint in front of the official
MiniCPM-V 4.7 35B-A3B demo Space. It exposes exactly one model,
`MiniCPM-V-4.7-35B-A3B` (the MoE variant: 35.2B total parameters,
about 3.5B active per token, 256K context). The 1B edge variant is
not served: any request that names `MiniCPM-V-4.7-1B` is routed to
35B-A3B, and any other model name returns a 400 error.

Verified on 2026-12-20: a minimal chat request on a warm Space takes
roughly 2–6 seconds; queueing and cold starts can add tens of seconds.
Its own `app.py` caps generation at 16,384 tokens, so that is the
output ceiling for this proxy as well.

Endpoints:

- `GET  /v1/models`
- `POST /v1/chat/completions` (streaming and non-streaming)
- `GET  /health` (status only without a key; full state with one)

Python 3.10+, standard library only, no dependencies.

## How it works

The proxy forwards each request to the Gradio API of the OpenBMB demo
Space and translates the answer back into OpenAI Chat Completions
format. The Space carries OpenBMB's own demo key, so you do not need
to register anything or hold any key of your own. The proxy only needs
its local `.api-key` to guard the local endpoint.

Upstream connections are pooled: the proxy keeps up to 4 keep-alive
HTTPS connections to the Space and reuses them across requests and
across the predict/SSE pair of each chat turn, so a new request skips
the ~0.6 s TLS handshake whenever an idle connection is available.
Idle connections are dropped after 60 seconds.

## Installation

```bash
git clone https://github.com/tiodwiki/MiniCPM-Proxy.git
cd MiniCPM-Proxy
printf 'sk-local-%s\n' "$(openssl rand -hex 12)" > .api-key
chmod 600 .api-key
./run.sh
```

The proxy listens on `http://127.0.0.1:8010/v1`. The contents of
`.api-key` are the local API key (it is not a ModelBest or OpenBMB
key). To expose the proxy to other machines, start it with
`HOST=0.0.0.0 ./run.sh` and keep the key. That serves plaintext HTTP,
so only use it on a trusted network or put a TLS reverse proxy in
front.

To run without authentication on a trusted single-user machine, pass
`--allow-no-auth` (for example `./run.sh --allow-no-auth`; `run.sh`
then omits the key file, and combining `--allow-no-auth` with
`--api-key`/`--api-key-file` is rejected). Never do
that on a shared or exposed host. Browser CORS is disabled by default;
opt in for one origin with `--cors-origin http://localhost:3000`.

For a permanent install, copy `deploy/minicpm-proxy.service.example`
to `~/.config/systemd/user/minicpm-proxy.service`, adjust the paths
(the example assumes the clone lives at `~/MiniCPM-Proxy`),
then:

```bash
systemctl --user daemon-reload
systemctl --user enable --now minicpm-proxy
```

```bash
systemctl --user status minicpm-proxy
systemctl --user restart minicpm-proxy
journalctl --user -u minicpm-proxy -f
```

## Security defaults

- Authentication is required by default. `--allow-no-auth` is the only
  way to disable it, and it is meant for a trusted local machine.
  When auth is on, `GET /v1/models` requires the key too; `GET /health`
  stays open for probes with a status-only response, and full state
  (version, pool, caches) requires the key. Keys shorter than 16
  characters, and key files readable by group/other, are refused at
  startup (the generated key above complies).
- CORS is off until `--cors-origin` names one explicit origin. The
  wildcard is never enabled implicitly.
- Media URLs must use port 80 or 443 and resolve only to public IP
  addresses (including NAT64/6to4-embedded ones); the fetch dials the
  validated IP and every redirect is revalidated and re-pinned. Keep
  the listener on `127.0.0.1` for untrusted clients.
- Request bodies are capped at 128 MB, media at 100 MB per file and
  128 MB fetched per request. Chat admission is weighted by body size
  (eight 16 MB units; one 128 MB request costs all eight) and extra
  requests get a 429 instead of exhausting memory. Four upstream
  connections run at once; further admitted requests wait up to 120 s
  for a pooled connection, then fail with a 504.

## OpenCode

Add this provider to `~/.config/opencode/opencode.json`:

```jsonc
{
  "providers": {
    "minicpm": {
      "name": "MiniCPM Local",
      "package": "@opencode/ai/providers/openai-compatible",
      "settings": {
        "baseURL": "http://127.0.0.1:8010/v1",
        "apiKey": "{file:~/MiniCPM-Proxy/.api-key}",
        "headerTimeout": 900000,
        "chunkTimeout": 900000,
        "timeout": 900000
      },
      "models": {
        "MiniCPM-V-4.7-35B-A3B": {
          "name": "MiniCPM-V 4.7 35B-A3B",
          "capabilities": {
            "tools": true,
            "input": ["text", "image", "video"],
            "output": ["text"]
          },
          "limit": { "context": 262144, "output": 16384 },
          "compatibility": { "reasoningField": "reasoning_content" },
          "variants": [
            {
              "id": "thinking",
              "body": {
                "chat_template_kwargs": { "enable_thinking": true }
              }
            }
          ]
        }
      }
    }
  }
}
```

Select the model with `/models` in the TUI, or:

```bash
opencode run --model minicpm/MiniCPM-V-4.7-35B-A3B "Hello"
```

The `#thinking` variant sends `enable_thinking: true`. It adds
latency and reasoning tokens; use it for hard OCR or reasoning tasks,
not as the default.

The 900000 ms timeouts sit above the proxy's 660 s upstream idle
timeout. That 660 s is a per-operation idle timeout (reset by every
upstream byte), not a total request deadline, and the Space's own
ModelBest call times out at 600 s; a very long generation can still
hit those. If you raise one, raise the other to match.

## Tests

```bash
python3 -m unittest discover -s tests -v
```

The suite is offline and covers payload construction, tool history,
SSE parsing, clamps, media safety and fetching, retries, error
mapping, connection-pool accounting, and the HTTP handler surface.

## Errors and retries

The proxy retries transient Space failures (HTTP 429, 500, 502, 503,
504, honoring `Retry-After`, and connection errors) for up to six
attempts; the sleeps between attempts total roughly 30 seconds, while
each attempt itself can take longer. Timeouts are not retried, and a
POST that may already have reached the Space is not resubmitted.
Invalid requests return 400, a full Space queue
returns 429, and upstream failures return 502/503/504 with an
OpenAI-style error object. A stream that fails mid-answer sends an
`error` event and stops without a success `finish_reason`; an upstream
error that arrives before any streamed content is returned as the HTTP
error status instead.

## Long context

The upstream server window is 262,144 tokens for prompt plus requested
output combined. The proxy estimates prompt tokens from the serialized
payload (bytes/3, plus 2048 per media file, minus a 16,384-token safety
margin) and reduces the requested `max_tokens` to fit, so the default
16384 output no longer caps usable prompt at 245,760 tokens. If the
prompt alone approaches the window, the requested output is clamped to
a 256-token floor and the upstream context error is returned as a
clear 400 telling the client to compact.

The upstream safety check also rejects a latest message over roughly
500 KB. The proxy forwards an oversized latest user message as several
turns of at most 450 KB (content unchanged), and truncates tool results
over 200 KB in the middle with a marker. Every chat request is logged
with `payload_bytes`, estimated prompt tokens and the effective
`max_tokens`, plus the upstream `prompt_tokens` usage when returned.

## Using from any OpenAI client

Base URL: `http://127.0.0.1:8010/v1`. API key: the contents of
`.api-key`.

```python
from pathlib import Path
from openai import OpenAI

client = OpenAI(
    base_url="http://127.0.0.1:8010/v1",
    api_key=(Path.home() / "MiniCPM-Proxy/.api-key").read_text().strip(),
)

resp = client.chat.completions.create(
    model="MiniCPM-V-4.7-35B-A3B",
    messages=[{"role": "user", "content": "Hello, introduce yourself briefly."}],
)
print(resp.choices[0].message.content)

# Streaming
stream = client.chat.completions.create(
    model="MiniCPM-V-4.7-35B-A3B",
    messages=[{"role": "user", "content": "Count from 1 to 5."}],
    stream=True,
)
for chunk in stream:
    print(chunk.choices[0].delta.content or "", end="", flush=True)
```

Images: `{"type": "image_url", "image_url": {"url": ...}}` parts.
Both `http(s)` URLs and `data:` URLs (base64) are accepted. Video:
`{"type": "video_url", ...}`, at most one video per conversation, and
it cannot be mixed with images in the same request.

## What the proxy sends

The model's official instruct-mode recommendations are
`temperature=0.7`, `top_p=0.95`, `top_k=100`, `repetition_penalty=1.03`,
`min_p=0.0`, `presence_penalty=0.0`, with thinking off by default. The
Space's own `top_p` default is 0.8; the proxy fills the model-card
value 0.95 unless the client sends one. Visual downsampling: the docs
default to `16x`, and `4x` is the finer-detail setting, so the proxy
uses `4x` for images and `16x` for video, with `max_slice_nums` 36 for
images and 1 for video.

| Item | Value |
|---|---|
| Model | 35B-A3B only (1B names routed here) |
| `temperature` / `top_p` / `top_k` | Client value, or 0.7 / 0.95 / 100 |
| `repetition_penalty`, `min_p`, `presence_penalty` | Not settable: the Space's Gradio `/predict` signature has 18 inputs and none of these is one of them; the upstream ModelBest API applies its own defaults |
| Max output | Client `max_tokens` / `max_completion_tokens`, or 16384 by default; clamped to 16384 (the Space's own hard cap), and further reduced near the 262,144-token context limit (see Long context) |
| Thinking | Off by default, `#thinking` variant sends `enable_thinking: true` |
| `system` / `developer` role | Merged into the first user turn (the Space has no system role) |
| Video frames | Capped at 64 by the Space (`max_frames`); the docs default is 128 |

Clients' sampling values are never overridden; only a requested
`max_tokens` may be reduced near the context limit. The defaults
above only fill the gaps. To use a lower default for
clients that omit `max_tokens`, start the proxy with
`--default-max-tokens 4096`.

## Known limitations

- **Output is capped at 16,384 tokens by the Space.** The cap is in
  the Space's `app.py` (`max_tokens` is clamped to 16384), not in this
  proxy, so a larger client value cannot lift it. To generate more,
  use the official API with your own ModelBest key or self-host.
- **Depends on OpenBMB's demo key**, which can be deactivated at any
  time. It was deactivated once in the past (requests then returned
  `Inference API HTTP 401: invalid_api_key`). If that happens again,
  the fix is to point your OpenAI client straight at the official API
  with your own ModelBest key (registered at
  <https://platform.modelbest.cn> or
  <https://platform.modelbest.ai>), `base_url=https://api.modelbest.cn/v1`.
  The proxy then has no further role.
- **Caps concurrency at 4 requests** on the Space side; excess
  requests queue. There is also a 100 MB upload limit per media file,
  a 64-frame video cap, and a 64-media-file cap per conversation.
- The proxy accepts at most 128 MB of request body and fetches media
  URLs itself. URLs must use port 80 or 443 and resolve only to public
  IP addresses (NAT64/6to4-embedded private addresses included); the
  connection then dials the validated IP directly, with the original
  hostname kept for TLS, so a rebinding DNS answer cannot redirect the
  fetch. Keep the proxy bound to `127.0.0.1` unless you trust every
  client. Downloaded
  media is cached for 15 minutes (at most 128 URLs) and uploaded media
  for one hour (at most 256 files). If a Space restart invalidates a
  cached path, both caches are cleared automatically. The request
  then retries once automatically with fresh uploads (for streaming,
  when the failure arrives before any content was sent); if a stream
  fails later than that, retry the request once.
- The Space sleeps after roughly 48 hours without traffic. The first
  request after a sleep can take tens of seconds; the proxy retries
  with roughly 30 seconds of backoff between attempts before reporting
  an upstream error.
- `stop`, `logprobs`, and `n > 1` are not supported by the Space and are
  ignored or rejected as appropriate. Non-text `response_format` modes
  (JSON object/schema) return 400 instead of silently producing prose.
- `reasoning_content` from earlier assistant turns is not replayed: the
  Space history format has no slot for it, so only visible content and
  tool calls carry over between turns.

## Running the model yourself

The official docs support vLLM, SGLang, llama.cpp, and Ollama for
MiniCPM-V 4.7; see
<https://github.com/OpenSQZ/MiniCPM-V-CookBook> for the per-framework
guides. For a quick local test on a GPU machine:

```bash
transformers serve openbmb/MiniCPM-V-4.7-35B-A3B --port 8000 --host 0.0.0.0
```

`transformers serve` is already OpenAI-compatible. For production
throughput, use vLLM or SGLang. If you self-host, you do not need
this proxy.
