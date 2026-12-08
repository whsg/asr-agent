# Project instructions (GitHub Copilot and Claude Code)

Live Arabic-to-German speech interpreter for Islamic sermons (khutba). A LiveKit
bot on one Runpod GPU Pod does VAD -> Cohere ASR -> Qwen3.8-27B translation
(GGUF via a local llama-server) -> Phonon German TTS, streamed back into the
room. Latency and translation fidelity are the two things that matter.

## Save tokens: where to look, what to skip

- Never read `.env` (secrets), `.venv/`, `__pycache__/`, `.pytest_cache/`,
  `.ruff_cache/` or `*.log`. Everything relevant is in the files below.
- `bot.py` is ~2500 lines: never read it whole. Grep for the symbol, then view
  a narrow range. Its sections, in order:
  - config (env parsing): `_env_*` helpers, then `# --- ASR`, `# --- Translation`
    (model, engine, llama.cpp, system prompt, context, thinking, seeds,
    glossary), `# --- TTS`, `# --- Audio output`, `# --- Scheduling`,
    `# --- Segmentation`, `# --- Sentence assembly`, `# --- Streaming ASR`
  - `Segmenter`, `SpeakerStream` (VAD per speaker), `GpuScheduler`
  - model helpers: `pick_device_dtype`, `translation_dtype`, `stage_schedulers`
  - `AsrEngine`, `clean_transcript`
  - translation: `load_chat_template`, `uses_thinking`, `chat_inputs`
    (builds the prompt), `translation_budget`, `ThinkingFilter`,
    `stream_translation`, `Translator` (transformers engine), `LlamaServer`
    (child process), `LlamaCppTranslator` (production engine, `/completion`)
  - TTS chunking: `split_speakable`, `final_chunks`; `PhononSynthesizer`,
    `SpeechSynthesizer`, `time_stretch`
  - sentence assembly (default): `incomplete_reason`, `merge_turns`
  - streaming ASR (experimental, `STREAMING_ASR=1`): `StreamingTranscript` (LocalAgreement: words
    fixed when two passes agree, sentences, buffer trim)
  - length control: `length_limit`, `with_length_limit`
  - pipeline: `Turn`, `TranslationContext`, `Pipeline` (`_stream_pass`,
    `_stream_flush`, `_translate`, `run_tts`, playout)
  - startup: `prepare_models`, `run_room`, `main`
- Other files: `backend/main.py` (FastAPI, issues LiveKit tokens, serves the
  client), `frontend/index.html` (browser client), `runpod-start.sh` (Pod setup
  and launch), `runpod-entrypoint.sh` (finds/downloads `llama-server`, starts
  `bot.py`), `test/` (all tests, no GPU needed).

## Commands

- Tests: `.venv/bin/python -m pytest -q test` (~25 s). Run only the file for
  the area you changed (see the `run-tests` skill).
- Lint: `.venv/bin/ruff check bot.py test/`; shell: `bash -n runpod-start.sh`.
- There is no GPU locally; never try to load the real models.

## Conventions

- Configuration is env-only, parsed at the top of `bot.py` with `_env_int`,
  `_env_flag`, `_env_positive_float`. On the Pod every variable is a Pod
  environment variable; a `.env` only fills in what the environment does not
  set. `bot.py` defaults apply to anything set nowhere. A new or changed
  variable must be added to the README configuration table, the only list of
  all variables.
- The translator prompt is always rendered by the official tokenizer of
  `TRANSLATION_MODEL` (`chat_inputs`) and sent to llama-server as token ids;
  llama.cpp never applies a template. Context is interleaved user/assistant
  pairs after the system prompt and seed examples.
- Translation is greedy (`temperature 0`). Reasoning, when enabled, never
  reaches captions or speech (`ThinkingFilter`).
- Tests import `bot` through `test/stubs.py` (fakes for torch, LiveKit, VAD;
  deterministic `TEST_ENV`). Add tests to the existing file for the area; keep
  them focused on behaviour.
- Code, comments and docs are in English. Comment only what needs explaining.
- Never commit credentials; LiveKit and Hugging Face secrets belong in Pod
  variables or the git-ignored `.env`.
