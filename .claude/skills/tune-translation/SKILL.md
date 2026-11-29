---
name: tune-translation
description: Change how the Arabic-to-German translation is produced - system prompt, context, thinking, glossary, seed examples, decoding speed or the translation model. Use for translation quality or latency work.
---

# Tuning the translation

All of it is in `bot.py`; grep for the names below instead of reading the file.

| Goal | Where | Env variable |
|---|---|---|
| Wording, register, Islamic terminology | `TRANSLATION_SYSTEM_PROMPT` default in `# --- Translation` | `TRANSLATION_SYSTEM_PROMPT` |
| Fixed worked examples in every prompt | `_parse_seed_context`, `SEED_CONTEXT` | `TRANSLATION_SEED_CONTEXT` (JSON pairs) |
| Guaranteed terms (whole words) | `_parse_glossary`, `apply_glossary` | `TRANSLATION_GLOSSARY` (`wrong=right,...`) |
| How much discourse the model sees | `TranslationContext`, `Pipeline._translate` | `TRANSLATION_CONTEXT_TURNS` |
| Reasoning before answering | `uses_thinking`, `chat_inputs`, `ThinkingFilter`, `stream_translation` | `TRANSLATION_THINKING`, `TRANSLATION_THINKING_TOKENS` |
| Output length cap | `translation_budget` | `TRANSLATION_TOKEN_RATIO`, `MAX_GEN_TOKENS` |
| Decode speed | `LlamaServer.command` | `LLAMA_SPEC_TYPE`, `LLAMA_CTX` |
| Model / quantisation | config block | `TRANSLATION_MODEL`, `LLAMA_GGUF_REPO`, `LLAMA_GGUF_FILE` |

Invariants that keep quality and latency:

- The prompt comes from the official chat template of `TRANSLATION_MODEL`
  (`chat_inputs`) and goes to llama-server as token ids. Order: system prompt,
  seed pairs, context pairs (user = Arabic, assistant = German), new text.
- `enable_thinking=False` closes an empty `<think></think>` block in the
  prompt, so the model answers at once. With thinking on, nothing before
  `</think>` may reach captions or TTS.
- The context must stay append-only between resets (`TranslationContext`
  with `prefix_cache`), otherwise llama-server re-processes the whole prompt:
  Qwen3.8's recurrent layers resume only from checkpoints near the end of the
  previous prompt.
- Decoding is greedy; `draft-mtp` speculative decoding does not change the
  output.
- A GGUF must share the tokenizer of `TRANSLATION_MODEL`
  (`LlamaCppTranslator._check_vocabulary` enforces it).

After a change: run `test/test_pipeline.py` and `test/test_translation.py`
(see the `run-tests` skill), and update the README configuration table and
`.env.example` for any new or changed variable. Real quality and latency can
only be judged on the Pod (`LOG_LEVEL=DEBUG` prints prompt/decode timings and
the reasoning).
