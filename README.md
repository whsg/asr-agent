# Arabic-to-German Live Interpreter

Live speech-to-speech interpreting of Arabic sermons (khutba) into German, in a
LiveKit room:

- **A Runpod GPU Pod** runs [bot.py](./bot.py): Silero-VAD segmentation,
  Cohere Transcribe Arabic ASR, **Qwen3.8-27B** (8-bit GGUF via llama.cpp) as
  translator and Gradium **Phonon** German speech on the CPU. Started with
  [runpod-start.sh](./runpod-start.sh), see [RUNPOD_DEPLOYMENT.md](./RUNPOD_DEPLOYMENT.md).
- **The browser client** ([frontend/index.html](./frontend/index.html), served
  by [backend/main.py](./backend/main.py)) sends the microphone and shows the
  Arabic transcript and the German translation; German speech is optional per
  session.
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

- **Adaptive end-of-speech.** A segment that already holds a full clause ends on
  a 0.7 s pause (`END_SILENCE_SECONDS`); one with less than `MIN_SENTENCE_SECONDS` of speech
  needs `SHORT_SEGMENT_SILENCE_SECONDS`, so a breath never ends a sentence.
- **Sentence assembly.** A segment is held and merged with the speaker's next
  one if it was split at `MAX_UTTERANCE_SECONDS`, ends on a comma, colon or
  semicolon, ends on a word that needs a continuation (و، في، من، أن، الذي، يا
  ...), or has fewer than `TRANSLATION_MIN_WORDS` words without a final mark.
  A held fragment is translated as is after `SENTENCE_HOLD_SECONDS` of silence
  or once `MAX_SENTENCE_SECONDS` of speech have been merged.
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

Configuration comes from the environment; on the Pod, set every variable as a
Pod environment variable. A `.env` in the repo root only fills in variables the
environment does not set (locally, for example). [.env.example](./.env.example)
lists every variable with the values the Pod runs. The defaults in `bot.py`
apply to anything set nowhere.

| Variable | Default | Description |
|---|---|---|
| `HF_TOKEN` | - | Hugging Face token for the gated Cohere and Phonon repos |
| `COHERE_MODEL` / `COHERE_LANGUAGE` | `CohereLabs/cohere-transcribe-arabic-07-2026` / `ar` | ASR model and language hint |
| `COHERE_4BIT` | `0` | Load the ASR in 4-bit to free VRAM |
| `TRANSLATION_MODEL` | `Qwen/Qwen3.8-27B` | Source of the chat template and tokenizer |
| `TRANSLATION_ENGINE` | `llamacpp` | `llamacpp` (local `llama-server` with a GGUF) or `transformers` (in-process) |
| `LLAMA_GGUF_REPO` / `LLAMA_GGUF_FILE` | `unsloth/Qwen3.8-27B-GGUF` / `Qwen3.8-27B-Q8_0.gguf` | GGUF of `TRANSLATION_MODEL`; the file may also be a local path |
| `LLAMA_CTX` / `LLAMA_THREADS` | `8192` / `1` | llama.cpp context window and CPU threads (the model runs fully on the GPU) |
| `LLAMA_SPEC_TYPE` | `draft-mtp` | llama-server speculative decoding; empty disables it |
| `LLAMA_SERVER_BIN` | `llama-server` | Path to the binary; `runpod-start.sh` downloads or builds it |
| `TRANSLATION_CONTEXT_TURNS` | `4` | Earlier turns sent as context (llama.cpp: grows to twice this); `0` is fastest |
| `TRANSLATION_THINKING` / `TRANSLATION_THINKING_TOKENS` | `off` / `1024` | Reasoning level and its token budget |
| `TRANSLATION_SYSTEM_PROMPT` / `TRANSLATION_SEED_CONTEXT` / `TRANSLATION_GLOSSARY` | built-in / none / none | Prompt, fixed example pairs, enforced terms |
| `TRANSLATION_4BIT` / `TRANSLATION_DTYPE` | `0` / `auto` | transformers engine only |
| `ASR_DEVICE` / `TRANSLATION_DEVICE` / `TTS_DEVICE` | `auto` / `auto` / `cpu` | `auto`, `cpu`, or `cuda:N` |
| `PHONON_MODEL` / `PHONON_VOICE` / `PHONON_THREADS` | `hf://gradium/phonon-40m-de` / model default / `0` | Phonon checkpoint, [voice](https://huggingface.co/gradium/phonon-voices) and CPU threads |
| `TORCH_CPU_THREADS` | `0` | CPU threads for PyTorch CPU ops such as the VAD |
| `LIVEKIT_ROOM` | `arabic-asr-live` | Room name (must match the web server) |
| `STREAM_TTS` / `INTERIM_CAPTIONS` | `1` / `1` | Speak each finished clause; live Arabic captions |
| `GPU_CONCURRENCY` | `2` (Runpod: `1`) | Model calls per device |
| `LENGTH_CONTROL` / `SPEECH_LAG_SECONDS` / `MIN_LENGTH_RATIO` | `1` / `5.0` / `0.6` | Shorter renderings once the voice lags behind the speaker |
| `MAX_PLAYOUT_SPEED` / `SPEEDUP_BACKLOG_SECONDS` / `MAX_AUDIO_BACKLOG_SECONDS` | `1.0` / `2` / `60` | Optional catch-up tempo; turn dropping as an emergency brake |
| `MAX_GEN_TOKENS` | `448` | Runaway guard only; a warning is logged if a request hits it |
| `END_SILENCE_SECONDS` / `MAX_UTTERANCE_SECONDS` / `MIN_SENTENCE_SECONDS` / `SHORT_SEGMENT_SILENCE_SECONDS` | `0.7` / `12.0` / `4.0` / `1.0` | Segmentation |
| `SENTENCE_ASSEMBLY` / `SENTENCE_HOLD_SECONDS` / `MAX_SENTENCE_SECONDS` / `TRANSLATION_MIN_WORDS` | `1` / `1.2` / `30` / `3` | Sentence assembly |

## Web client on your PC

The app loads `.env` from this directory or the parent directory
(`LIVEKIT_URL`, `LIVEKIT_API_KEY`, `LIVEKIT_API_SECRET`, `LIVEKIT_ROOM`).

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m uvicorn backend.main:app --host 127.0.0.1 --port 8000
```

Open <http://127.0.0.1:8000>, optionally enable German speech, and press
**Start microphone**.

## Tests

The tests replace every GPU, model and LiveKit dependency with fakes, so they
run on any machine:

```bash
python -m pip install numpy pytest python-dotenv
python -m pytest -q test
```
