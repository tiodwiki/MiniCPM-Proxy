# OpenAI-compatible proxy for the `openbmb/MiniCPM-V-4.7-Demo` Space

That Space is **not** an OpenAI endpoint. It hosts a Gradio UI that calls
`https://api.modelbest.cn/v1` with OpenBMB's API key. The only exposed endpoint
is the Gradio API `/predict`.

`proxy.py` wraps that Gradio API and exposes OpenAI-compatible endpoints:

- `GET  /v1/models`
- `POST /v1/chat/completions` (streaming and non-streaming)
- `GET  /health`

Requires Python 3.9+; standard library only, no dependencies.

## Installation

```bash
git clone https://github.com/tiodwiki/MiniCPM-Proxy.git
cd MiniCPM-Proxy
printf 'sk-local-%s\n' "$(openssl rand -hex 12)" > .api-key
chmod 600 .api-key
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

Other options: `--space <other-space-url>`, `--timeout <seconds>`, `--host`, `--port`.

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

| Parameter | Official recommendation | Current setup |
|---|---|---|
| Model | 35B-A3B for quality/high throughput; 1B for edge | 35B for tools/agents; 1B available for chat |
| Context | 256K | 262144 |
| `temperature` | 0.7 | 0.7 (sent by OpenCode) |
| `top_p` | 0.95 | 0.95 |
| `top_k` | 100 | 100 |
| `repetition_penalty` | 1.03 | Not available through the Space |
| `min_p` / `presence_penalty` | 0.0 / 0 | Defaults, not sent |
| Thinking | Off for normal answers; on for hard OCR/reasoning | Off by default; `#thinking` variant |
| `max_slice_nums` | 36 for images, 1 for video | Automatic 36 / 1 |
| `downsample_mode` | 4x for detail, 16x for efficiency | 4x images, 16x video |
| `max_num_frames` | 128 | 64 (Space limit) |
| System role | Natively supported | Merged into the first user turn |
| Tool calling | Supported | Supported; tested with 35B |

Things that cannot be fixed on the proxy side because of Space API limits:

- `repetition_penalty=1.03` is not exposed by the Space's `predict` endpoint.
- `max_num_frames` is capped at 64, not 128.
- There is no native `system` role.
- `stack_frames` and `use_image_id` are not exposed.
- Demo quota, concurrency of 4, and the Space can sleep.

For maximum quality, run the model yourself with vLLM (`vllm serve ...`) or use
the official API with your own key. The setup machine has no GPU (2 vCPU,
11 GB RAM), so self-hosting 35B-A3B is unrealistic; the official API is the best
path, and this Space proxy is a low-cost option for experiments.

## Things to know

| Item | Status |
|---|---|
| `system` / `developer` message | Merged into the first user turn because the Space has no system role |
| `stream` + `stream_options.include_usage` | Supported |
| `temperature`, `top_p`, `top_k`, `max_tokens` | Supported |
| Thinking / reasoning | Set `"thinking": true`; output appears in `reasoning_content` |
| `tools` / `tool_choice` | Supported, including replaying assistant tool calls and multi-turn tool results |
| `stop`, `n`, `response_format`/JSON schema, `logprobs` | Not supported |
| Limits | 64 images per conversation, uploads up to 100 MB |
| Concurrency | The Space allows 4 concurrent requests; excess requests queue |
| Sleep | The Space sleeps after roughly 48 hours without traffic; the first request may be slow |

**Warning:** this proxy uses the OpenBMB demo API key embedded in the Space. Do
not rely on it for routine or production use — the quota can run out, rate
limits can change, and the Space owner can modify it. Do not expose the proxy
to the internet without `--api-key`.

## More production-ready alternatives

1. **Official API (easiest, already OpenAI-compatible)**  
   Create a key at <https://platform.modelbest.cn>, then:

   ```python
   client = OpenAI(
       base_url="https://api.modelbest.cn/v1",
       api_key="YOUR_API_KEY",
   )
   ```

   No Space or proxy needed.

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
