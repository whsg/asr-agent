# Deploy on Runpod

The interpreter runs continuously as a **Runpod GPU Pod** (not Serverless),
started with [runpod-start.sh](./runpod-start.sh). It runs the bot and the web
backend together.

## GPU

Cohere ASR and Qwen3.8-27B (`Qwen3.8-27B-Q8_0.gguf`, 29.0 GB) share `cuda:0`;
Phonon speaks on the CPU. Use a GPU with at least **48 GB of VRAM**, preferably
in Secure Cloud. llama.cpp refuses to offload layers to the CPU, so a GPU that
is too small fails at startup instead of running slowly.

## Setup

1. Deploy a GPU Pod with Runpod Base **Ubuntu 24.04, CUDA 12.8.1**. Clone the
   repository to `/workspace/asr-agent` on persistent workspace storage. Do not
   upload a local `.venv` or model cache.
2. Accept the Hugging Face terms for
   [Cohere Transcribe Arabic](https://huggingface.co/CohereLabs/cohere-transcribe-arabic-07-2026)
   and [Gradium Phonon German](https://huggingface.co/gradium/phonon-40m-de)
   with the account that owns `HF_TOKEN`. Qwen3.8 is public.
3. Set the credentials as Pod environment variables (stored as secrets):

   | Variable | Example |
   |---|---|
   | `HF_TOKEN` | `hf_xxxxxxxxx` |
   | `LIVEKIT_URL` | `wss://your-project.livekit.cloud` |
   | `LIVEKIT_API_KEY` | `APIxxxxxxxx` |
   | `LIVEKIT_API_SECRET` | `xxxxxxxxxxxxxxxx` |
   | `LIVEKIT_ROOM` | `arabic-asr-live` (optional) |

   Alternatively upload a filled-in, git-ignored `.env` to
   `/workspace/asr-agent/.env` and run `chmod 600` on it; Pod environment
   variables take precedence over it:

   ```powershell
   scp -P PORT -i "C:\path\to\ssh-key" .env USER@HOST:/workspace/asr-agent/.env
   ```

4. Expose port `8000` as HTTP.
5. In the Pod terminal:

   ```bash
   cd /workspace/asr-agent
   bash runpod-start.sh
   ```

The script installs system and Python packages, checks that PyTorch sees the
GPU, finds or downloads `llama-server` (pinned CUDA 12.8 release `b12361`) and
starts the bot and the FastAPI backend. Models download on the first start into
`/workspace/.cache/huggingface` and are reused afterwards.

Translator defaults (Qwen3.8 GGUF, MTP decoding, context) live in `bot.py`;
override any of them as a Pod variable, for example `TRANSLATION_THINKING=low`
or `TRANSLATION_CONTEXT_TURNS=6`. See [.env.example](./.env.example).

The backend's `/api/session` has no authentication and issues 30-minute
LiveKit participant tokens to anyone who can reach the Pod's HTTP URL. Do not
share that URL with untrusted users without adding access control.

## Verify startup

The log reports the GPU, ASR loading, TTS warm-up, the translator and the
LiveKit check, and finally:

```text
READY: Bot is in room 'arabic-asr-live' ...
```

Open the Pod's HTTP proxy URL (or run the web client locally, see the
[README](./README.md)), enable German speech if desired and press
**Start microphone**. Bot and browser must use the same LiveKit project and
room. `/api/health` checks the web backend.

With `LOG_LEVEL=DEBUG` every translation logs llama.cpp's prompt and decode
timings (`llama.cpp: prompt N tok ... X tok/s`); a small N on most turns shows
that the prompt cache is reused.

## Troubleshooting

- **401/403 from Hugging Face:** `HF_TOKEN` is wrong or its account has not
  accepted the Cohere or Phonon terms.
- **LiveKit rejected:** check `LIVEKIT_URL` (must start with `wss://`),
  `LIVEKIT_API_KEY`, `LIVEKIT_API_SECRET` and `LIVEKIT_ROOM`.
- **llama-server exits while loading:** the bot prints the last lines of
  `/tmp/llama-server.log`. Out of memory: use a larger GPU, lower `LLAMA_CTX`,
  or set `COHERE_4BIT=1`. A problem with MTP decoding: set `LLAMA_SPEC_TYPE=`
  (empty).
- **CUDA architecture or binary error from llama-server:** build llama.cpp
  `b12361` for the Pod's GPU and set `LLAMA_SERVER_BIN` to the built
  `llama-server`; the entrypoint uses a binary from `LLAMA_SERVER_BIN`, `PATH`
  or `/workspace/bin` before downloading one.
