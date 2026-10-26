# OpenAI-compatible proxy untuk Space `openbmb/MiniCPM-V-4.7-Demo`

Space tersebut **bukan** OpenAI endpoint. Isinya UI Gradio yang memanggil
`https://api.modelbest.cn/v1` memakai API key milik OpenBMB. Endpoint yang
tersedia hanya Gradio API `/predict`.

`proxy.py` membungkus Gradio API itu menjadi endpoint OpenAI:

- `GET  /v1/models`
- `POST /v1/chat/completions` (streaming & non-streaming)
- `GET  /health`

Hanya butuh Python 3.9+, tanpa dependency (stdlib).

## Instalasi

```bash
git clone https://github.com/tiodwiki/MiniCPM-Proxy.git
cd MiniCPM-Proxy
printf 'sk-local-%s\n' "$(openssl rand -hex 12)" > .api-key
chmod 600 .api-key
./run.sh
```

Proxy listen di `http://127.0.0.1:8010/v1`. Untuk permanen, salin
`deploy/minicpm-proxy.service.example` ke
`~/.config/systemd/user/minicpm-proxy.service`, sesuaikan path-nya, lalu:

```bash
systemctl --user daemon-reload
systemctl --user enable --now minicpm-proxy
```

## Jalankan

Kalau memakai systemd:

```bash
systemctl --user status minicpm-proxy
systemctl --user restart minicpm-proxy
journalctl --user -u minicpm-proxy -f
```

Kalau manual:

```bash
cd MiniCPM-Proxy
./run.sh
```

`.api-key` berisi key lokal yang dibuat saat instalasi. Key ini hanya berlaku
untuk proxy ini, bukan key API ModelBest/OpenBMB.

Kalau perlu diakses dari container/mesin lain:

```bash
HOST=0.0.0.0 ./run.sh
```

Base URL: `http://127.0.0.1:8010/v1`  
API key: isi `.api-key`

Opsi lain: `--space <url-space-lain>`, `--timeout <detik>`, `--host`, `--port`.

## OpenCode

Tambahkan provider berikut ke `~/.config/opencode/opencode.json`:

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

Model yang tersedia:

```text
minicpm/MiniCPM-V-4.7-1B
minicpm/MiniCPM-V-4.7-35B-A3B
```

Pilih lewat `/models` di TUI, atau langsung:

```bash
opencode run --model minicpm/MiniCPM-V-4.7-35B-A3B "Halo"
```

Untuk tugas agent/tool calling, pakai **35B-A3B**. Model 1B bisa chat dan
melihat gambar, tetapi belum stabil untuk memanggil tool.

Varian thinking (untuk OCR/reasoning sulit) tersedia lewat:

```bash
opencode run --thinking --model "minicpm/MiniCPM-V-4.7-35B-A3B#thinking" "..."
```

Thinking menambah latency dan token, jadi jangan dipakai sebagai default.

## Pakai dari client OpenAI

Base URL: `http://127.0.0.1:8010/v1`  
API key: isi `.api-key` (atau nilai `--api-key` kalau diisi manual).

### Python

```python
from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:8010/v1", api_key="dummy")

resp = client.chat.completions.create(
    model="MiniCPM-V-4.7-1B",          # atau MiniCPM-V-4.7-35B-A3B
    messages=[{"role": "user", "content": "Halo, perkenalkan dirimu singkat."}],
)
print(resp.choices[0].message.content)

# Streaming
stream = client.chat.completions.create(
    model="MiniCPM-V-4.7-1B",
    messages=[{"role": "user", "content": "Hitung 1 sampai 5."}],
    stream=True,
)
for chunk in stream:
    print(chunk.choices[0].delta.content or "", end="", flush=True)
```

### Gambar

```python
resp = client.chat.completions.create(
    model="MiniCPM-V-4.7-1B",
    messages=[{
        "role": "user",
        "content": [
            {"type": "text", "text": "Jelaskan isi gambar ini."},
            {"type": "image_url", "image_url": {"url": "https://contoh.com/foto.jpg"}},
        ],
    }],
)
```

URL `http(s)` dan data URL (`data:image/png;base64,...`) sama-sama didukung.
Video bisa lewat part `{"type": "video_url", ...}` (maks. 1 video per percakapan,
tidak boleh dicampur gambar).

## Kesesuaian dengan docs resmi (v4.7 CookBook)

Dibandingkan dengan rekomendasi resmi di
<https://github.com/OpenSQZ/MiniCPM-V-CookBook/blob/main/docs/pages/v4.7/overview.md>:

| Parameter | Rekomendasi resmi | Setup sekarang |
|---|---|---|
| Model | 35B-A3B untuk kualitas/high-throughput; 1B untuk edge | 35B untuk tool/agent; 1B tersedia untuk chat |
| Context | 256K | 262144 |
| `temperature` | 0.7 | 0.7 (dikirim OpenCode) |
| `top_p` | 0.95 | 0.95 |
| `top_k` | 100 | 100 |
| `repetition_penalty` | 1.03 | Tidak bisa lewat Space |
| `min_p` / `presence_penalty` | 0.0 / 0 | Default, tidak dikirim |
| Thinking | Off untuk jawaban biasa; on untuk OCR/reasoning sulit | Off default; varian `#thinking` |
| `max_slice_nums` | 36 gambar, 1 video | Otomatis 36 / 1 |
| `downsample_mode` | 4x untuk detail, 16x untuk efisiensi | 4x gambar, 16x video |
| `max_num_frames` | 128 | 64 (batas Space) |
| System role | Didukung native | Digabung ke user pertama |
| Tool calling | Didukung | Didukung; 35B sudah dites |

Yang tidak bisa diperbaiki dari sisi proxy karena dibatasi API Space:

- `repetition_penalty=1.03` tidak diekspos oleh `predict` di Space.
- `max_num_frames` dibatasi 64, bukan 128.
- Tidak ada role `system` asli.
- `stack_frames` dan `use_image_id` tidak diekspos.
- Kuota demo, concurrency 4, dan Space bisa tidur.

Untuk hasil paling maksimal, jalankan model sendiri via vLLM (`vllm serve ...`)
atau pakai API resmi dengan key sendiri. Di mesin ini tidak ada GPU (2 vCPU,
11 GB RAM), jadi self-host 35B-A3B tidak realistis; API resmi adalah jalur
terbaik, proxy Space ini jalur hemat untuk eksperimen.

## Yang perlu diketahui

| Hal | Status |
|---|---|
| `system` / `developer` message | Digabung ke user turn pertama, karena Space tidak punya role system |
| `stream` + `stream_options.include_usage` | Didukung |
| `temperature`, `top_p`, `top_k`, `max_tokens` | Didukung |
| Thinking / reasoning | Set `"thinking": true`; hasil di `reasoning_content` |
| `tools` / `tool_choice` | Didukung, termasuk replay assistant tool call + hasil tool multi-turn |
| `stop`, `n`, `response_format`/JSON schema, `logprobs` | Tidak didukung |
| Batas | 64 gambar per percakapan, upload maks. 100 MB |
| Concurrency | Space membatasi 4 request bersamaan, sisanya antre |
| Sleep | Space tidur setelah ±48 jam tanpa trafik; request pertama bisa lambat |

**Peringatan:** proxy ini memakai API key demo OpenBMB yang ada di Space. Untuk
pemakaian rutin/produksi jangan bergantung pada ini — kuota bisa habis, rate
limit bisa berubah, dan Space bisa dimodifikasi pemiliknya. Jangan ekspos proxy
ke internet tanpa `--api-key`.

## Alternatif yang lebih proper

1. **API resmi (paling gampang, sudah OpenAI-compatible)**  
   Buat key di <https://platform.modelbest.cn>, lalu:

   ```python
   client = OpenAI(
       base_url="https://api.modelbest.cn/v1",
       api_key="KEY_ANDA",
   )
   ```

   Tidak perlu Space atau proxy sama sekali.

2. **Self-host model 1B** (butuh GPU):

   ```bash
   transformers serve openbmb/MiniCPM-V-4.7-1B --port 8000 --host 0.0.0.0
   ```

   Server `transformers serve` sudah OpenAI-compatible. Untuk 35B-A3B atau
   performa produksi, pakai vLLM/SGLang sesuai cookbook OpenBMB.

3. **Fork Space + tambah route `/v1/chat/completions`**  
   Bisa, karena `app.py` sudah berisi logika forwarding ke upstream. Tapi tetap
   butuh API key sendiri, jadi tidak ada keuntungan dibanding opsi 1.
