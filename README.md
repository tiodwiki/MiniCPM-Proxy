# OpenAI-compatible proxy for MiniCPM-V 4.7 (35B-A3B)

A local OpenAI-compatible endpoint in front of the official
MiniCPM-V 4.7 35B-A3B demo Space. It exposes exactly one model,
`MiniCPM-V-4.7-35B-A3B` (the MoE variant: 35.2B total parameters,
about 3.5B active per token, 256K context). The 1B edge variant is
not served: any request that names `MiniCPM-V-4.7-1B` is routed to
35B-A3B, and any other model name returns a 400 error.

Verified on 2026-11-08: the demo Space answers a minimal chat request
in about 5 seconds.

Endpoints:

- `GET  /v1/models`
- `POST /v1/chat/completions` (streaming and non-streaming)
- `GET  /health` (reports the active mode)

Python 3.9+, standard library only, no dependencies.

## Two modes

**Space mode (default, no API key needed).** Forwards to the Gradio
API of the OpenBMB demo Space. The Space carries OpenBMB's own demo
key, so you do not need to register anything. Limitations: the demo
key can be deactivated by OpenBMB at any time, the Space caps
concurrency at 4 requests (excess queues), and the Space sleeps after
roughly 48 hours without traffic (first request after that is slow).

**Direct mode (optional, your own ModelBest key).** Skips the Space
and calls the official OpenAI-compatible API directly. Use it when the
Space is broken or you need more than 4 concurrent requests. See
[Direct mode](#direct-mode-optional-with-your-own-modelbest-key).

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
`HOST=0.0.0.0 ./run.sh` and keep the key.

For a permanent install, copy `deploy/minicpm-proxy.service.example`
to `~/.config/systemd/user/minicpm-proxy.service`, adjust the paths,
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

Select the model with `/models` in the TUI, or:

```bash
opencode run --model minicpm/MiniCPM-V-4.7-35B-A3B "Hello"
```

The `#thinking` variant sends `enable_thinking: true`. It adds
latency and reasoning tokens; use it for hard OCR or reasoning tasks,
not as the default.

## Using from any OpenAI client

Base URL: `http://127.0.0.1:8010/v1`. API key: the contents of
`.api-key`.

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

Images: `{"type": "image_url", "image_url": {"url": ...}}` parts.
Both `http(s)` URLs and `data:` URLs (base64) are accepted. Video:
`{"type": "video_url", ...}`, at most one video per conversation, and
it cannot be mixed with images in the same request.

## What the proxy sends

The model's official instruct-mode recommendations are
`temperature=0.7`, `top_p=0.95`, `top_k=100`, `repetition_penalty=1.03`,
`min_p=0.0`, `presence_penalty=0.0`, with thinking off by default.
Visual downsampling follows the same docs: `4x` for images, `16x` for
video, `max_slice_nums` 36 for images and 1 for video.

How far that reaches depends on the mode:

| Item | Space mode | Direct mode |
|---|---|---|
| Model | 35B-A3B only (1B names routed here) | 35B-A3B only |
| Context | 262144 | 262144 |
| `temperature` / `top_p` / `top_k` | Client value, or 0.7 / 0.95 / 100 | Client value, or 0.7 / 0.95 / 100 |
| `repetition_penalty`, `min_p`, `presence_penalty` | Not settable: the Space's Gradio signature has 18 inputs and none of these is one of them; the Space uses its own upstream defaults | 1.03 / 0.0 / 0.0 by default, client value wins |
| Thinking | Off by default, `#thinking` variant | Same |
| `system` / `developer` role | Merged into the first user turn | Native `system` role |
| Video frames | Capped at 64 by the Space | No client-side cap |

Clients that send their own sampling values are never overridden by
the proxy; the defaults above only fill the gaps.

## Direct mode (optional, with your own ModelBest key)

Register a key at <https://platform.modelbest.cn> (mainland China
console, for `api.modelbest.cn`) or
<https://platform.modelbest.ai> (international console, for
`api.modelbest.ai`), then:

```bash
printf 'YOUR_MAP_KEY\n' > .modelbest-key
chmod 600 .modelbest-key
./run.sh --upstream https://api.modelbest.cn/v1 --upstream-key-file .modelbest-key
```

The key is also read from `UPSTREAM_API_KEY` or `MODELBEST_API_KEY`.
The local endpoint and `.api-key` do not change; OpenCode
configuration stays the same. For a permanent install, base the
systemd unit on
`deploy/minicpm-proxy-upstream.service.example`.

Direct mode is also what you get if you skip the proxy entirely:

```python
client = OpenAI(
    base_url="https://api.modelbest.cn/v1",
    api_key="YOUR_API_KEY",
)
```

The proxy still earns its keep as a stable local endpoint, as model
aliasing (1B names resolve to 35B-A3B), and as the
`reasoning` to `reasoning_content` field rename that clients expect.

## Known limitations

- **Space mode depends on OpenBMB's demo key.** It was deactivated
  once in the past (requests then returned
  `Inference API HTTP 401: invalid_api_key`). If that happens again,
  switch to direct mode with your own key.
- **Space mode caps concurrency at 4 requests**; excess requests
  queue. There is also a 100 MB upload limit per media file and a
  64-frame video cap.
- The Space sleeps after roughly 48 hours without traffic. The first
  request after a sleep is slow; the Space wakes on request.
- `stop`, `n`, `response_format`/JSON schema, and `logprobs` are not
  supported by the Space and are not passed through.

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
