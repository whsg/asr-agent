# Arabic-to-German Live Interpreter

Live speech-to-speech interpreting of Arabic sermons (khutba) into German, in a
LiveKit room:

- **A Runpod GPU Pod** runs [bot.py](./bot.py): Silero-VAD segmentation,
  Cohere Transcribe Arabic ASR, **Qwen3.8-27B** (8-bit GGUF via llama.cpp) as
  translator and Gradium **Phonon** German speech on the CPU. Started with
  [runpod-start.sh](./runpod-start.sh), see [RUNPOD_DEPLOYMENT.md](./RUNPOD_DEPLOYMENT.md).
- **The browser client** ([frontend/index.html](./frontend/index.html), served
  by [backend/main.py](./backend/main.py)) sends the microphone and shows every
  sentence side by side: the spoken Arabic and its German translation, with a
  status per row (done and its latency, fragments merged, shortened by length
  control, suspiciously short, no translation), running totals, a filter for
  the flagged rows, and copy/CSV export for review. German speech is optional
  per session.
- **LiveKit Cloud** connects both.

The Cohere and Phonon German repositories are gated: accept their terms on
Hugging Face and set `HF_TOKEN`. Qwen3.8 is public.

> **License:** Phonon's German model is **CC BY-NC 4.0** - not for commercial
> use without an agreement with Gradium.

## Pipeline

Every stage is an independent worker with its own queue, so stage N of one
utterance overlaps stage N+1 of the previous one:

```text
mic track -> VAD thread -> ASR -> translation (token stream) -> TTS (clause chunks) -> playout -> LiveKit audio
             per speaker   |________ bounded, priority-scheduled GPU slots _________|            real time
```

| Property | Why it matters |
|---|---|
| **Playout is its own task** | `AudioSource.capture_frame()` blocks at playback speed; outside the translation worker it cannot add each turn's playback time to the next turn's latency. |
| **No global GPU lock** | A bounded `GpuScheduler` admits a few calls at once and serves waiters by priority, so TTS and the final ASR outrank best-effort live captions. |
| **Streaming translation into chunked TTS** | The first finished clause is spoken while the rest is still being generated. |
| **VAD on a worker thread** | Silero VAD does not run on the event loop. |
| **Backpressure** | If synthesis falls behind, playout first speeds up (pitch unchanged), and only then is the oldest unplayed turn dropped. |
| **Context-aware translation** | Every turn carries the previous source/translation pairs, so a fragment is translated against the discourse it belongs to. |

### Translator

Qwen3.8-27B runs as `Qwen3.8-27B-Q8_0.gguf` (29.0 GB) in a local
`llama-server` child process on the translation GPU. The prompt is rendered by
the official Qwen3.8 chat template and sent as token ids, so llama.cpp applies
no template of its own; a startup check rejects a GGUF whose vocabulary does
not match the tokenizer.

- **System prompt:** a built-in Islamic-sermon interpreter prompt
  (`TRANSLATION_SYSTEM_PROMPT` replaces it) plus optional fixed example pairs
  (`TRANSLATION_SEED_CONTEXT`) and a whole-word glossary
  (`TRANSLATION_GLOSSARY`, e.g. `Gott=Allah`).
- **Thinking:** off by default (`TRANSLATION_THINKING=off`); the template then
  closes an empty reasoning block, so the model answers at once. With `low`,
  `medium` or `xhigh` it reasons first; only the text after `</think>` is
  captioned and spoken, and a reasoning that exceeds
  `TRANSLATION_THINKING_TOKENS` is discarded and the turn translated again
  without thinking.
- **Speed:** `LLAMA_SPEC_TYPE=draft-mtp` decodes with the multi-token-prediction
  head built into the GGUF (greedy output unchanged). The rolling context grows
  to twice `TRANSLATION_CONTEXT_TURNS` and then drops the oldest half at once,
  so most prompts extend the previous one and llama-server only processes the
  new tokens (Qwen3.8's recurrent layers cannot reuse a prompt that changed
  near its start).

### Keeping sentences whole

- **Streaming ASR (experimental, `STREAMING_ASR=1`).** Cohere is run live the way
  simultaneous interpreting systems run an offline ASR model (the
  LocalAgreement policy of whisper-streaming): the speaker's audio is
  re-transcribed every `ASR_STEP_SECONDS` while it grows, and a word is fixed
  once two consecutive passes agree on it. A sentence goes to the translator as
  soon as its final mark (`.` `؟` `!`) is fixed and followed by a fixed word, so
  a pause mid-sentence never splits it and two sentences spoken without a pause
  are still translated separately. A final mark at the very end is accepted
  after `STREAM_END_SILENCE_SECONDS` of silence, text without one after
  `STREAM_HOLD_SECONDS`. VAD pauses (`STREAM_PAUSE_SECONDS`) only mark where the
  audio buffer is trimmed once its sentences are translated; beyond
  `MAX_STREAM_BUFFER_SECONDS` everything heard is translated and the buffer
  starts over.
- **Segment-by-segment (default, `STREAMING_ASR=0`).** Each VAD
  segment is transcribed once. A segment that already holds a full clause ends
  on a 0.7 s pause (`END_SILENCE_SECONDS`); one with less than
  `MIN_SENTENCE_SECONDS` of speech needs `SHORT_SEGMENT_SILENCE_SECONDS`.
  **Sentence assembly** holds a segment and merges it with the next one if it
  was split at `MAX_UTTERANCE_SECONDS`, ends on a comma, colon or semicolon,
  ends on a word that needs a continuation (و، في، من، أن، الذي، يا ...), or
  has fewer than `TRANSLATION_MIN_WORDS` words without a final mark. A held
  fragment is translated as is after `SENTENCE_HOLD_SECONDS` of silence or once
  `MAX_SENTENCE_SECONDS` of speech have been merged.
- **Growing TTS chunks.** The first chunk stays short for a fast start; later
  chunks grow up to `TTS_MAX_CHUNK_CHARS`.

### Truncation safeguards

- ASR and translator token budgets are derived from the input with a wide
  margin, and the bot **logs a warning naming the variable to raise** whenever
  a request hits its budget.
- **Length control keeps pace without losing content.** German runs longer
  than Arabic, so at normal speed a continuous sermon would leave the voice
  further behind with every sentence. Once the voice lags more than
  `SPEECH_LAG_SECONDS`, the translator is asked for the same content in fewer
  words (never below `MIN_LENGTH_RATIO` of the Arabic duration) until the lag
  is back. Playout stays at normal speed; dropping whole queued turns (never
  the one being spoken) is only an emergency brake at
  `MAX_AUDIO_BACKLOG_SECONDS`. `MAX_PLAYOUT_SPEED` above 1 adds a faster
  playout (WSOLA) from `SPEEDUP_BACKLOG_SECONDS` before that brake.
- `split_speakable` is covered by a property test that asserts the spoken
  chunks reassemble the translation word for word.

Every turn is reported on one line:

```text
turn a1b2-7 | asr 410ms | mt 820ms (first token 170ms) | tts 640ms in 3 chunk(s)
            -> 4.1s audio (rtf 0.16) | first audio 1.12s after speech end | backlog 0.6s
```

## Configuration

Configuration comes from the environment. On the Pod, set the variables as Pod
environment variables (Edit Pod; credentials as Runpod secrets via the key
icon). A `.env` in the repo root only fills in what the environment does not
set, for example locally. Anything set nowhere uses the default below;
"Runpod:" marks a different value that `runpod-start.sh` sets on the Pod.

| Variable | Default | Description |
|---|---|---|
| `LIVEKIT_URL` / `LIVEKIT_API_KEY` / `LIVEKIT_API_SECRET` | - | LiveKit project (`wss://...`) and API credentials, required |
| `LIVEKIT_ROOM` | `arabic-asr-live` | Room name (must match the web server) |
| `HF_TOKEN` | - | Hugging Face token for the gated Cohere and Phonon repos, required |
| `BACKEND_HOST` / `BACKEND_PORT` | Runpod: `0.0.0.0` / `8000` | FastAPI web server address |
| `LOG_LEVEL` | `INFO` | `DEBUG` adds per-stage timings and llama.cpp prompt/decode stats |
| `HF_HOME` / `HF_HUB_CACHE` / `TORCH_EXTENSIONS_DIR` | Runpod: `/workspace/.cache/huggingface` / `$HF_HOME/hub` / `/workspace/.cache/torch_extensions` | Model and build caches on the persistent volume |
| `COHERE_MODEL` / `COHERE_LANGUAGE` | `CohereLabs/cohere-transcribe-arabic-07-2026` / `ar` | ASR model and language hint |
| `COHERE_4BIT` | `0` | Load the ASR in 4-bit to free VRAM |
| `ASR_TOKENS_PER_SECOND` | `25` | ASR token budget per second of audio; raise it if "ASR hit its budget" is logged |
| `TRANSLATION_MODEL` | `Qwen/Qwen3.8-27B` | Source of the chat template and tokenizer |
| `TRANSLATION_BACKEND` | `qwen` | `qwen` or `chat` (any instruction-tuned model steered by the system prompt) |
| `TRANSLATION_ENGINE` | `llamacpp` | `llamacpp` (local `llama-server` with a GGUF) or `transformers` (in-process) |
| `TRANSLATION_SOURCE_LANG` / `TRANSLATION_TARGET_LANG` | `ar` / `de` | ISO 639-1 language codes |
| `LLAMA_GGUF_REPO` / `LLAMA_GGUF_FILE` | `unsloth/Qwen3.8-27B-GGUF` / `Qwen3.8-27B-Q8_0.gguf` | GGUF of `TRANSLATION_MODEL`; the file may also be a local path |
| `LLAMA_CTX` / `LLAMA_THREADS` | `8192` / `1` | llama.cpp context window and CPU threads (the model runs fully on the GPU) |
| `LLAMA_SPEC_TYPE` | `draft-mtp` | llama-server speculative decoding; empty disables it |
| `LLAMA_STARTUP_SECONDS` / `LLAMA_SERVER_LOG` | `900` / `llama-server.log` (Runpod: `/tmp/llama-server.log`) | llama-server load timeout and log file |
| `LLAMA_SERVER_BIN` | `llama-server` | Path to the binary; `llama-server` searches `PATH` and `/workspace/bin` |
| `LLAMA_SERVER_DOWNLOAD_URL` / `LLAMA_TAG` / `LLAMA_DIR` | CUDA 12.8 release `b12361` / `b12361` / `/tmp/llama.cpp` | Otherwise download that release, else build `LLAMA_TAG` in `LLAMA_DIR` |
| `TRANSLATION_CONTEXT_TURNS` | `4` | Earlier turns sent as context (llama.cpp: grows to twice this); `0` is fastest |
| `TRANSLATION_THINKING` / `TRANSLATION_THINKING_TOKENS` | `off` / `1024` | Reasoning level and its token budget |
| `TRANSLATION_TOKEN_RATIO` | `3.0` | Translator output budget as a multiple of the source length |
| `TRANSLATION_SYSTEM_PROMPT` / `TRANSLATION_SEED_CONTEXT` / `TRANSLATION_GLOSSARY` | built-in / none / none | Prompt, fixed example pairs (JSON), enforced terms (`wrong=right,...`) |
| `TRANSLATION_4BIT` / `TRANSLATION_DTYPE` | `0` / `auto` | transformers engine only |
| `ASR_DEVICE` / `TRANSLATION_DEVICE` / `TTS_DEVICE` | `auto` / `auto` / `cpu` (Runpod: `cuda:0` / `cuda:0` / `cpu`) | `auto`, `cpu`, or `cuda:N` |
| `PHONON_MODEL` / `PHONON_VOICE` / `PHONON_THREADS` | `hf://gradium/phonon-40m-de` / model default / `0` (Runpod: `2`) | Phonon checkpoint, [voice](https://huggingface.co/gradium/phonon-voices) and CPU threads |
| `TORCH_CPU_THREADS` | `0` (Runpod: `1`) | CPU threads for PyTorch CPU ops such as the VAD |
| `STREAM_TTS` / `INTERIM_CAPTIONS` | `1` / `1` | Speak each finished clause; live Arabic captions (`STREAMING_ASR=0`; streaming captions every pass) |
| `TTS_FIRST_CHUNK_CHARS` / `TTS_CHUNK_CHARS` / `TTS_MAX_CHUNK_CHARS` / `TTS_MIN_CHUNK_CHARS` | `40` / `110` / `240` / `25` | Length of the first and later spoken chunks, the forced cut, the minimum |
| `GPU_CONCURRENCY` | `2` (Runpod: `1`) | Model calls per device |
| `AUDIO_QUEUE_MS` | `800` | LiveKit buffer in front of the audio encoder |
| `LENGTH_CONTROL` / `SPEECH_LAG_SECONDS` / `MIN_LENGTH_RATIO` | `1` / `5.0` / `0.6` | Shorter renderings once the voice lags behind the speaker |
| `MAX_PLAYOUT_SPEED` / `SPEEDUP_BACKLOG_SECONDS` / `MAX_AUDIO_BACKLOG_SECONDS` | `1.0` / `2` / `60` | Optional catch-up tempo; turn dropping as an emergency brake |
| `OUTPUT_EXPANSION_WARNING` | `2.0` | Warn when a turn makes more German seconds than this per Arabic second |
| `MAX_GEN_TOKENS` | `448` | Runaway guard only; a warning is logged if a request hits it |
| `STREAMING_ASR` / `ASR_STEP_SECONDS` / `STREAM_PAUSE_SECONDS` | `0` / `1.0` / `0.4` | Experimental streaming ASR; a pass per second of new speech; VAD pause that marks a trim point |
| `STREAM_END_SILENCE_SECONDS` / `STREAM_HOLD_SECONDS` / `MAX_STREAM_BUFFER_SECONDS` | `1.0` / `2.5` / `20` | Silence that confirms a sentence end at the pause / releases text without one; longest buffer per pass |
| `END_SILENCE_SECONDS` / `MAX_UTTERANCE_SECONDS` / `MIN_SENTENCE_SECONDS` / `SHORT_SEGMENT_SILENCE_SECONDS` | `0.7` / `12.0` / `4.0` / `1.0` | Segmentation (`MAX_UTTERANCE_SECONDS` applies to both paths, the rest to `STREAMING_ASR=0`) |
| `SENTENCE_ASSEMBLY` / `SENTENCE_HOLD_SECONDS` / `MAX_SENTENCE_SECONDS` / `TRANSLATION_MIN_WORDS` | `1` / `1.2` / `30` / `3` | Sentence assembly (`STREAMING_ASR=0`) |

## Web client on your PC

The app loads `.env` from this directory or the parent directory
(`LIVEKIT_URL`, `LIVEKIT_API_KEY`, `LIVEKIT_API_SECRET`, `LIVEKIT_ROOM`).

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m uvicorn backend.main:app --host 127.0.0.1 --port 8000
```

Open <http://127.0.0.1:8000>, optionally tick **Deutsche Sprachausgabe**, and
press **Mikrofon starten**.

## Tests

The tests replace every GPU, model and LiveKit dependency with fakes, so they
run on any machine:

```bash
python -m pip install numpy pytest python-dotenv
python -m pytest -q test
```
