---
name: runpod-debug
description: Start, configure or debug the interpreter on the Runpod GPU Pod - runpod-start.sh, llama-server startup, model downloads, LiveKit connection, VRAM. Use when the bot does not reach READY or behaves differently on the Pod.
---

# Runpod startup and debugging

Start: `bash runpod-start.sh` in `/workspace/asr-agent`. Flow:

1. `runpod-start.sh`: apt and pip install into `.venv`, loads `.env` (Pod
   variables take precedence), checks CUDA, sets Pod-specific env
   (`HF_HOME=/workspace/.cache/huggingface`, `cuda:0`, `GPU_CONCURRENCY=1`,
   thread caps, `LLAMA_SERVER_LOG=/tmp/llama-server.log`), then starts
   `runpod-entrypoint.sh` and the FastAPI backend on port 8000.
2. `runpod-entrypoint.sh`: uses `LLAMA_SERVER_BIN`, `llama-server` on `PATH`,
   `/workspace/bin` and similar, else downloads the pinned CUDA 12.8 release
   `b12361`; then `python bot.py`.
3. `bot.py` `prepare_models`: starts `LlamaServer` first (loads the 29 GB GGUF
   in parallel), loads Cohere ASR, Phonon, waits for llama-server, checks the
   GGUF vocabulary, warms up; `main` then logs `READY: Bot is in room ...`.

Every setting is a Pod environment variable (complete list in the README
configuration table); change it under Edit Pod, which restarts the Pod.

| Symptom | Look at | Usual fix |
|---|---|---|
| 401/403 during download | log line with the repo | `HF_TOKEN` account must accept Cohere and Phonon terms |
| `llama-server exited with code ...` | tail printed by the bot, `/tmp/llama-server.log` | OOM: larger GPU, lower `LLAMA_CTX`, `COHERE_4BIT=1`; MTP error: `LLAMA_SPEC_TYPE=` |
| `does not match the tokenizer` | `LLAMA_GGUF_*` vs `TRANSLATION_MODEL` | use a GGUF of the same model |
| CUDA/binary error from llama-server | `/tmp/llama-server.log` | build `b12361` for the GPU, set `LLAMA_SERVER_BIN` |
| `LiveKit rejected the credentials` | `LIVEKIT_*` | URL must be `wss://...`; same project/room as the client |
| Slow first token | `LOG_LEVEL=DEBUG`: `llama.cpp: prompt N tok` | large N on most turns means the prompt cache misses (see `tune-translation`) |
| Audio lags or turns skipped | per-turn `turn ...` log lines (backlog field) | check `tts`/`mt` times, `MAX_AUDIO_BACKLOG_SECONDS` |

Keep `/api/session` private: it issues LiveKit tokens without authentication.
