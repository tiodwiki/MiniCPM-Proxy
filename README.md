# OpenAI-compatible proxy for MiniCPM-V 4.7

That Space (`openbmb/MiniCPM-V-4.7-Demo`) is **not** an OpenAI endpoint and
does not run the model: it is a Gradio front-end that forwards every request
to `https://api.modelbest.cn/v1` (ModelBest's OpenAI-compatible API) using an
API key stored in the Space's secrets.

As of October 2026 the whole public demo chain is broken: the original Space
does not boot (`hf-mount` init failure), and its duplicates either run without
a key or with an OpenBMB-deactivated key that answers:

```text
Inference API HTTP 401: {"error":{"code":"invalid_api_key","message":"API 密钥无效或已停用","type":"invalid_api_key"}}
```

`proxy.py` therefore supports two upstream modes and exposes the same local
OpenAI-compatible endpoints in both:

- **Space mode (default)**: wraps a Space's Gradio API `/predict`.
- **Direct mode (`--upstream`, recommended)**: skips Spaces entirely and
  forwards to the official OpenAI-compatible API with your own ModelBest (MAP)
  API key.

Endpoints:

- `GET  /v1/models`
- `POST /v1/chat/completions` (streaming and non-streaming)
- `GET  /health` (reports the active mode)

Requires Python 3.9+; standard library only, no dependencies.

## Direct mode with your own API key (recommended)

Register a MAP key at <https://platform.modelbest.cn> (mainland China console,
for `api.modelbest.cn`) or <https://platform.modelbest.ai> (international
console, for `api.modelbest.ai`), then:

```bash
printf 'YOUR_MAP_KEY\n' > .modelbest-key
chmod 600 .modelbest-key
./run.sh --upstream https://api.modelbest.cn/v1 --upstream-key-file .modelbest-key
```

The key is also read from the `UPSTREAM_API_KEY` or `MODELBEST_API_KEY`
environment variable. Restarting is the same as in Space mode, except the
systemd unit should be based on
`deploy/minicpm-proxy-upstream.service.example`.

Direct mode keeps the same local endpoint (`http://127.0.0.1:8010/v1`,
`.api-key` unchanged) and is better than going through the Space in every way:
no demo-key quota that others can drain or deactivate, no Space
sleep/cold-start, the Space's 4-request concurrency cap disappears, the native
`system` role is used instead of prepending text to the first user turn, and
model-level limits no longer depend on the demo front-end.

OpenCode configuration is unchanged - keep
`http://127.0.0.1:8010/v1` + `.api-key` as shown below.

If you do not need the proxy at all, point your OpenAI client straight at the
API (`base_url=https://api.modelbest.cn/v1`, `api_key=<your MAP key>`); the
proxy only exists to keep a stable local endpoint and add convenience mapping
(model aliases, `thinking` variant, `reasoning_content` field).

## Installation

```bash
git clone https://github.com/tiodwiki/MiniCPM-Proxy.git
cd MiniCPM-Proxy
printf 'sk-local-%s\n' "$(openssl rand -hex 12)" > .api-key
chmod 600 .api-key
./run.sh
```

The proxy listens on `http://127.0.0.1:8010/v1`. To run it permanently, copy
`deploy/minicpm-proxy.service.example` (Space mode) or
`deploy/minicpm-proxy-upstream.service.example` (direct mode) to
`~/.config/systemd/user/minicpm-proxy.service`, adjust the paths, then:

```bash
systemctl --user daemon-reload
systemctl --user enable --now minicpm-proxy
```

## Running

With systemd:

```bash
systemctl --user status minicpm-proxy
systemctl --user restart minicpm-proxy
journalctl --user -u minicpm-proxy -f
```

Manually:

```bash
cd MiniCPM-Proxy
./run.sh
```

`.api-key` contains the local key generated during installation. It only applies
to this proxy and is not a ModelBest/OpenBMB API key.

To access the proxy from another container or machine:

```bash
HOST=0.0.0.0 ./run.sh
```

Base URL: `http://127.0.0.1:8010/v1`  
API key: the contents of `.api-key`

Other options: `--space <other-space-url>`, `--upstream <api-base-url>`,
`--upstream-key <key>`, `--upstream-key-file <path>`, `--timeout <seconds>`,
`--host`, `--port`. In direct mode the key is also read from
`UPSTREAM_API_KEY` / `MODELBEST_API_KEY`.

## OpenCode

Add the following provider to `~/.config/opencode/opencode.json`:

```jsonc
{
  "providers": {
    "minicpm": {
      "name": "MiniCPM Local",
      "package": "@opencode/ai/providers/openai-compatible",
      "settings": {
        "baseURL": "http://127.0.0.1:8010/v1",
        "apiKey": "{file:~/MiniCPM-Proxy/.api-key}",
        "timeout": 600000
      },
      "models": {
        "MiniCPM-V-4.7-1B": {
          "name": "MiniCPM-V 4.7 1B",
          "capabilities": {
            "tools": true,
            "input": ["text", "image"],
            "output": ["text"]
          },
          "limit": { "context": 262144, "output": 16384 },
          "compatibility": { "reasoningField": "reasoning_content" }
        },
        "MiniCPM-V-4.7-35B-A3B": {
          "name": "MiniCPM-V 4.7 35B-A3B",
          "capabilities": {
            "tools": true,
            "input": ["text", "image"],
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

Available models:

```text
minicpm/MiniCPM-V-4.7-1B
minicpm/MiniCPM-V-4.7-35B-A3B
```

Select one via `/models` in the TUI, or directly:

```bash
opencode run --model minicpm/MiniCPM-V-4.7-35B-A3B "Hello"
```

Use **35B-A3B** for agent/tool-calling tasks. The 1B model can chat and
understand images, but its tool calling is not yet reliable.

The thinking variant (for hard OCR/reasoning) is available via:

```bash
opencode run --thinking --model "minicpm/MiniCPM-V-4.7-35B-A3B#thinking" "..."
```

Thinking adds latency and tokens, so do not use it as the default.

## Using from an OpenAI client

Base URL: `http://127.0.0.1:8010/v1`  
API key: the contents of `.api-key` (or the `--api-key` value if set manually).

### Python

```python
from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:8010/v1", api_key="dummy")

resp = client.chat.completions.create(
    model="MiniCPM-V-4.7-1B",          # or MiniCPM-V-4.7-35B-A3B
    messages=[{"role": "user", "content": "Hello, introduce yourself briefly."}],
)
print(resp.choices[0].message.content)

# Streaming
stream = client.chat.completions.create(
    model="MiniCPM-V-4.7-1B",
    messages=[{"role": "user", "content": "Count from 1 to 5."}],
    stream=True,
)
for chunk in stream:
    print(chunk.choices[0].delta.content or "", end="", flush=True)
```

### Images

```python
resp = client.chat.completions.create(
    model="MiniCPM-V-4.7-1B",
    messages=[{
        "role": "user",
        "content": [
            {"type": "text", "text": "Describe what is in this image."},
            {"type": "image_url", "image_url": {"url": "https://example.com/photo.jpg"}},
        ],
    }],
)
```

Both `http(s)` URLs and data URLs (`data:image/png;base64,...`) are supported.
Video can be sent with a `{"type": "video_url", ...}` part (max. 1 video per
conversation, and it cannot be mixed with images).

## Compatibility with the official docs (v4.7 CookBook)

Compared with the official recommendations at
<https://github.com/OpenSQZ/MiniCPM-V-CookBook/blob/main/docs/pages/v4.7/overview.md>:

| Parameter | Official recommendation | Space mode | Direct mode |
|---|---|---|---|
| Model | 35B-A3B for quality/high throughput; 1B for edge | 35B for tools/agents; 1B available for chat | both, native |
| Context | 256K | 262144 | 262144 |
| `temperature` | 0.7 | 0.7 (sent by OpenCode) | 0.7 |
| `top_p` | 0.95 | 0.95 | 0.95 |
| `top_k` | 100 | 100 | 100 (`0` becomes `-1` upstream) |
| `repetition_penalty` | 1.03 | Not available through the Space | Send `"repetition_penalty"` in the payload** |
| `min_p` / `presence_penalty` | 0.0 / 0 | Defaults, not sent | Defaults, not sent |
| Thinking | Off for normal answers; on for hard OCR/reasoning | Off by default; `#thinking` variant | Same |
| `max_slice_nums` | 36 for images, 1 for video | Automatic 36 / 1 | Automatic 36 / 1 |
| `downsample_mode` | 4x for detail, 16x for efficiency | 4x images, 16x video | 4x images, 16x video |
| `max_num_frames` | 128 | 64 (Space limit) | N/A (no client-side frame sampling) |
| System role | Natively supported | Merged into the first user turn | Native `system` role |
| Tool calling | Supported | Supported; tested with 35B | Supported (native passthrough) |

\*\* Direct mode forwards unknown generation OpenAI fields where the upstream
accepts them.

Space-mode limitations that direct mode removes: the demo-key quota, the
4-request concurrency cap, Space sleep/cold start, 64-frame and image-count
capping, and the missing `system` role. `repetition_penalty` still needs the
upstream to accept the extra field (undocumented; harmless if ignored).

For maximum quality, run the model yourself with vLLM (`vllm serve ...`) or use
the official API with your own key. The setup machine has no GPU (2 vCPU,
11 GB RAM), so self-hosting 35B-A3B is unrealistic; the official API is the best
path, and this Space proxy is a low-cost option for experiments.

## Things to know

| Item | Status |
|---|---|
| `system` / `developer` message | Space mode: merged into the first user turn; direct mode: native `system` role |
| `stream` + `stream_options.include_usage` | Supported (both modes) |
| `temperature`, `top_p`, `top_k`, `max_tokens` | Supported (both modes) |
| Thinking / reasoning | Set `"thinking": true`; output appears in `reasoning_content` (upstream's `reasoning` field is renamed) |
| `tools` / `tool_choice` | Supported, including replaying assistant tool calls and multi-turn tool results |
| `stop`, `n`, `response_format`/JSON schema, `logprobs` | Not supported |
| Limits | 64 images per conversation, uploads up to 100 MB (Space mode); upstream defaults (direct mode) |
| Concurrency | Space mode: 4 concurrent requests, excess queue; direct mode: upstream account limits |
| Sleep | Space mode: the Space sleeps after roughly 48 hours without traffic; direct mode: none |

**Warning (Space mode):** the Space normally uses the OpenBMB demo API key
embedded in its secrets. That key has already been deactivated once ("API
invalid or disabled"); no public duplicate has a working key. Do not rely on
Space mode for routine or production use. Do not expose either mode to the
internet without `--api-key`.

## More production-ready alternatives

1. **Direct mode in this proxy (recommended)** - exactly what `--upstream`
   does; see above. Alternatively skip the proxy and use the API directly:

   ```python
   client = OpenAI(
       base_url="https://api.modelbest.cn/v1",
       api_key="YOUR_API_KEY",
   )
   ```

   Bonus: this also restores the MiniCPM demo **web UI** - duplicate the Space
   into your own account and set a new secret `OPENAI_API_KEY` (or
   `LIS_API_KEY`) with your own MAP key. The Space's front-end is fine; only
   its key was missing.

2. **Self-host the 1B model** (requires a GPU):

   ```bash
   transformers serve openbmb/MiniCPM-V-4.7-1B --port 8000 --host 0.0.0.0
   ```

   `transformers serve` is already OpenAI-compatible. For 35B-A3B or production
   performance, use vLLM/SGLang as described in the OpenBMB cookbook.

3. **Fork the Space and add a `/v1/chat/completions` route**  
   This is possible because `app.py` already contains the forwarding logic to
   the upstream API. However, it still requires your own API key, so there is no
   advantage over option 1.
