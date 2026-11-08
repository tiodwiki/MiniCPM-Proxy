# OpenAI-compatible proxy for MiniCPM-V 4.7 (35B-A3B)

Serves **only** `MiniCPM-V-4.7-35B-A3B` — the MoE variant from the official
model card — through a local OpenAI-compatible endpoint. The 1B variant is
not exposed: requests that name it (or any unknown/alias model name) are
routed to 35B-A3B.

The proxy has two upstream modes; **direct mode is the default** (`run.sh`
selects it automatically):

- **Direct mode (default)**: forwards to the official OpenAI-compatible API
  (`api.modelbest.cn`) with your own ModelBest (MAP) API key.
- **Space mode** (`UPSTREAM=""` or omit `--upstream`): wraps a Space's Gradio
  API `/predict`. Legacy only — as of October 2026 every public demo Space is
  broken (boot failure or an OpenBMB-deactivated demo key answering
  `Inference API HTTP 401: invalid_api_key`), so do not use it.

Endpoints:

- `GET  /v1/models`
- `POST /v1/chat/completions` (streaming and non-streaming)
- `GET  /health` (reports the active mode)

Requires Python 3.9+; standard library only, no dependencies.

## Setup (direct mode, default)

Register a MAP key at <https://platform.modelbest.cn> (mainland China console,
for `api.modelbest.cn`) or <https://platform.modelbest.ai> (international
console, for `api.modelbest.ai`), then:

```bash
printf 'YOUR_MAP_KEY\n' > .modelbest-key
chmod 600 .modelbest-key
./run.sh
```

`run.sh` automatically uses direct mode against
`https://api.modelbest.cn/v1` as long as `.modelbest-key` exists (override
with `UPSTREAM=...` / `UPSTREAM_KEY_FILE=...` environment variables, or pass
`--upstream` / `--upstream-key` / `--upstream-key-file` explicitly).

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
printf 'YOUR_MAP_KEY\n' > .modelbest-key   # your ModelBest API key
chmod 600 .modelbest-key
./run.sh
```

The proxy listens on `http://127.0.0.1:8010/v1`. To run it permanently, copy
`deploy/minicpm-proxy.service.example` to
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

Other options: `--upstream <api-base-url>`, `--upstream-key <key>`,
`--upstream-key-file <path>`, `--space <other-space-url>` (Space mode only),
`--timeout <seconds>`, `--host`, `--port`. In direct mode the upstream key is
also read from `UPSTREAM_API_KEY` / `MODELBEST_API_KEY`.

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

Available model:

```text
minicpm/MiniCPM-V-4.7-35B-A3B
```

Select it via `/models` in the TUI, or directly:

```bash
opencode run --model minicpm/MiniCPM-V-4.7-35B-A3B "Hello"
```

35B-A3B is the only model served by this proxy: it handles chat, image
understanding, and agent/tool-calling tasks. The 1B edge variant is not
offered (requests naming it are silently routed to 35B-A3B).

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

### Images

```python
resp = client.chat.completions.create(
    model="MiniCPM-V-4.7-35B-A3B",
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

| Parameter | Official recommendation | Space mode | Direct mode (default) |
|---|---|---|---|
| Model | 35B-A3B for quality/high throughput; 1B for edge | 35B-A3B only | 35B-A3B only |
| Context | 256K | 262144 | 262144 |
| `temperature` | 0.7 | 0.7 default | 0.7 default |
| `top_p` | 0.95 | 0.95 default | 0.95 default |
| `top_k` | 100 | 100 default | 100 default (`0` becomes `-1` upstream) |
| `repetition_penalty` | 1.03 | N/A - not in the Space's 18-input Gradio signature | 1.03 default (sent as `repetition_penalty`) |
| `min_p` / `presence_penalty` | 0.0 / 0 | N/A (not part of the Space signature) | 0.0 / 0 default (sent when the upstream accepts them) |
| Thinking | Off for normal answers; on for hard OCR/reasoning | Off by default; `#thinking` variant | Same |
| `max_slice_nums` | 36 for images, 1 for video | Automatic 36 / 1 | Automatic 36 / 1 |
| `downsample_mode` | 4x for detail, 16x for efficiency | 4x images, 16x video | 4x images, 16x video |
| `max_num_frames` | 128 | 64 (Space limit) | N/A (no client-side frame sampling) |
| System role | Natively supported | Merged into the first user turn | Native `system` role |
| Tool calling | Supported | Supported; tested with 35B | Supported (native passthrough) |

Sampling defaults: the proxy sends the official set
(`temperature=0.7`, `top_p=0.95`, `top_k=100`, `repetition_penalty=1.03`,
`min_p=0.0`, `presence_penalty=0`) whenever the client does not set a value
itself, so responses follow the official recommendations out of the box.

Space-mode limitations that direct mode removes: the demo-key quota, the
4-request concurrency cap, Space sleep/cold start, 64-frame and image-count
capping, and the missing `system` role.

For maximum quality, run the model yourself with vLLM (`vllm serve ...`) or use
the official API with your own key (which is exactly what this proxy does in
its default direct mode). The setup machine has no GPU (2 vCPU, 11 GB RAM), so
self-hosting 35B-A3B is unrealistic; the official API behind the proxy is the
best path.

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

1. **Skip the proxy and use the official API directly** - the proxy's default
   direct mode is just a stable local endpoint around this:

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

2. **Self-host the 35B-A3B model** (requires a GPU):

   ```bash
   transformers serve openbmb/MiniCPM-V-4.7-35B-A3B --port 8000 --host 0.0.0.0
   ```

   `transformers serve` is already OpenAI-compatible. For production
   performance, use vLLM/SGLang as described in the OpenBMB cookbook.

3. **Fork the Space and add a `/v1/chat/completions` route**  
   This is possible because `app.py` already contains the forwarding logic to
   the upstream API. However, it still requires your own API key, so there is no
   advantage over option 1.
