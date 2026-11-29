---
name: run-tests
description: Run and extend the test suite of the live interpreter. Use when verifying a change to bot.py, the Runpod scripts or the tests, or when a test fails.
---

# Running the tests

No GPU, model or network is needed: `test/stubs.py` replaces torch, LiveKit,
Silero VAD and dotenv with fakes and sets a deterministic `TEST_ENV` (engine
`transformers`, MTP off). The `bot` fixture in `test/conftest.py` imports
`bot.py` through it.

Run only the file for the area you changed, then the full suite once at the end:

| Changed area in `bot.py` | Test file |
|---|---|
| Segmenter, sentence assembly, TTS chunking, `Pipeline`, `TranslationContext`, `ThinkingFilter`, playout speed | `test/test_pipeline.py` |
| `chat_inputs` prompt, system prompt, glossary/seeds, `translation_dtype`, device placement, schedulers | `test/test_translation.py` |
| `LlamaServer`, `LlamaCppTranslator`, `pin_cuda_device`, llama.cpp startup order | `test/test_llamacpp.py` (starts a fake `llama-server` subprocess) |
| `PhononSynthesizer`, TTS device | `test/test_phonon.py` |
| `prepare_models` warm-up and readiness | `test/test_startup.py` |

```bash
.venv/bin/python -m pytest -q test/test_pipeline.py          # one area
.venv/bin/python -m pytest -q test -k "context or thinking"  # by name
.venv/bin/python -m pytest -q test                           # all, ~25 s
.venv/bin/ruff check bot.py test/
bash -n runpod-start.sh runpod-entrypoint.sh
```

When adding a test:

- Put it in the file for the area; reuse its fakes (`FakeTranslator`,
  `FakeSpeech`, `make_pipeline`, `run_turns` in `test_pipeline.py`; the `llama`
  fixture in `test_llamacpp.py`).
- Patch module settings with `monkeypatch.setattr(bot, "NAME", value)`; a
  setting read at import time needs a subprocess import (see
  `test_tts_defaults_to_its_own_cpu_scheduler`).
- Test behaviour a change introduces or fixes, not constants or defaults.
