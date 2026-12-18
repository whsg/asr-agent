"""Arabic-to-German live speech-to-speech agent for a LiveKit room.

The agent is a streaming pipeline. Every stage is an independent worker with
its own queue, so stage N of one utterance overlaps stage N+1 of the previous
one and the GPU never idles while the CPU works (or vice versa):

    mic track -> VAD thread -> ASR -> translation (token stream)
              -> TTS (clause chunks) -> playout task -> LiveKit audio track

Results are sent back to the speaker as data messages:

  topic "cohere-transcript":  {"type": "interim" | "final", "id": str, "text": str}
  topic "asr-translation":    {"type": "translation", "id": str, "text": str}

The translation is published incrementally while it is generated, and each
finished clause is spoken immediately instead of waiting for the whole
sentence, which is what keeps the spoken output close to real time.

Models run on one or more GPUs (see ASR_DEVICE / TRANSLATION_DEVICE); the
translator can also run as a local llama.cpp server (TRANSLATION_ENGINE), and
the default Phonon TTS runs on the CPU.
"""
from __future__ import annotations

import asyncio
import collections
import contextlib
import heapq
import itertools
import json
import logging
import os
import queue
import re
import secrets
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import torch
from dotenv import load_dotenv
from livekit import api, rtc
from silero_vad import load_silero_vad

load_dotenv(Path(__file__).resolve().parent / ".env")

logging.basicConfig(
    level=os.getenv("LOG_LEVEL", "INFO").strip().upper() or "INFO",
    format="%(asctime)s %(levelname)s %(message)s",
    stream=sys.stdout,
)
logger = logging.getLogger("asr-bot")
logging.getLogger("livekit").setLevel(logging.WARNING)

# Fragmentation is the usual reason a T4 runs out of memory halfway through a
# session even though the totals fit; expandable segments avoid that.
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")


def _env_flag(name: str, default: bool = False) -> bool:
    raw = os.getenv(name, "").strip().lower()
    if not raw:
        return default
    return raw in ("1", "true", "yes", "on")


def _env_positive_float(name: str, default: float) -> float:
    """Reads a positive float from the env, falling back to the default."""
    raw = os.getenv(name, "").strip()
    if not raw:
        return default
    try:
        value = float(raw)
    except ValueError:
        logger.warning("Invalid %s=%r; using %s instead", name, raw, default)
        return default
    if value <= 0:
        logger.warning("%s must be > 0; using %s instead", name, default)
        return default
    return value


def _env_nonnegative_float(name: str, default: float) -> float:
    """Like _env_positive_float, but 0 is a valid value (usually "disabled")."""
    raw = os.getenv(name, "").strip()
    if not raw:
        return default
    try:
        value = float(raw)
    except ValueError:
        logger.warning("Invalid %s=%r; using %s instead", name, raw, default)
        return default
    if value < 0:
        logger.warning("%s must be >= 0; using %s instead", name, default)
        return default
    return value


def _env_int(name: str, default: int, minimum: int = 1) -> int:
    """Reads an integer >= minimum from the env, falling back to the default."""
    raw = os.getenv(name, "").strip()
    if not raw:
        return default
    try:
        value = int(raw)
    except ValueError:
        logger.warning("Invalid %s=%r; using %s instead", name, raw, default)
        return default
    if value < minimum:
        logger.warning("%s must be >= %d; using %s instead", name, minimum, default)
        return default
    return value


ROOM_NAME = os.getenv("LIVEKIT_ROOM", "arabic-asr-live")
BOT_IDENTITY = "arabic-asr-bot"
SETTINGS_TOPIC = "asr-settings"
TRANSLATION_TOPIC = "asr-translation"
TRANSCRIPT_TOPIC = "cohere-transcript"

HF_TOKEN = os.getenv("HF_TOKEN", "").strip() or None
ASR_DEVICE = os.getenv("ASR_DEVICE", "auto").strip().lower()
TRANSLATION_DEVICE = os.getenv("TRANSLATION_DEVICE", "auto").strip().lower()
TTS_DEVICE = os.getenv("TTS_DEVICE", "").strip().lower()

# --- ASR -------------------------------------------------------------------
COHERE_MODEL_NAME = os.getenv("COHERE_MODEL", "CohereLabs/cohere-transcribe-arabic-07-2026")
COHERE_4BIT = _env_flag("COHERE_4BIT")
COHERE_LANGUAGE = os.getenv("COHERE_LANGUAGE", "ar").strip() or "ar"

# --- Translation -----------------------------------------------------------
TRANSLATION_MODEL = os.getenv("TRANSLATION_MODEL", "Qwen/Qwen3-4B-Instruct-2507")
TRANSLATION_BACKEND = os.getenv("TRANSLATION_BACKEND", "qwen").strip().lower()
# chat/qwen: any instruction-tuned model, steered by TRANSLATION_SYSTEM_PROMPT.
# translategemma: Google's dedicated MT model, whose template writes its own
# instruction and rejects a system role - steerable only by example.
if TRANSLATION_BACKEND not in ("qwen", "chat", "translategemma"):
    raise ValueError("TRANSLATION_BACKEND must be chat, qwen or translategemma.")
TRANSLATION_SOURCE_LANG = os.getenv("TRANSLATION_SOURCE_LANG", "ar").strip() or "ar"
TRANSLATION_TARGET_LANG = os.getenv("TRANSLATION_TARGET_LANG", "de").strip() or "de"
# 4-bit NF4 dequantises every weight on every decoded token, which on a T4 is
# 2-4x slower than fp16 *and* costs translation quality. fp16 is therefore the
# default; this flag forces 4-bit, and 4-bit is also used automatically when
# fp16 does not fit into the remaining VRAM.
TRANSLATION_4BIT = _env_flag("TRANSLATION_4BIT")
# Activation/compute dtype of the translator: auto, float16, bfloat16 or float32.
# auto keeps the device default, except for TranslateGemma on GPUs whose default
# is float16 (e.g. T4): Gemma 3 activations exceed float16's 65504 maximum, which
# yields NaN logits and only special tokens, so auto uses bfloat16 there.
TRANSLATION_DTYPE = os.getenv("TRANSLATION_DTYPE", "auto").strip().lower() or "auto"
# Runtime of the translator:
#   transformers - in-process PyTorch model (TRANSLATION_4BIT / TRANSLATION_DTYPE apply).
#   llamacpp     - a local llama-server process running a GGUF of the same model.
#                  On a T4 it uses fp16 tensor cores with fp32 accumulation, so
#                  Gemma 3 neither overflows nor needs slow bf16 emulation, and
#                  8-bit (Q8_0) keeps nearly the full model quality.
# The prompt/template is identical: token ids still come from the official
# processor of TRANSLATION_MODEL.
TRANSLATION_ENGINE = os.getenv("TRANSLATION_ENGINE", "transformers").strip().lower()
if TRANSLATION_ENGINE not in ("transformers", "llamacpp"):
    raise ValueError("TRANSLATION_ENGINE must be transformers or llamacpp.")
LLAMA_SERVER_BIN = os.getenv("LLAMA_SERVER_BIN", "").strip() or "llama-server"
# GGUF of TRANSLATION_MODEL: a Hugging Face repo + file name, or a local file path.
# The defaults are the TranslateGemma 12B GGUF, so any other model needs its own.
if (TRANSLATION_ENGINE == "llamacpp" and TRANSLATION_BACKEND != "translategemma"
        and not os.getenv("LLAMA_GGUF_FILE", "").strip()):
    raise ValueError("TRANSLATION_ENGINE=llamacpp with a non-TranslateGemma model needs "
                     "LLAMA_GGUF_REPO/LLAMA_GGUF_FILE for a GGUF of TRANSLATION_MODEL.")
LLAMA_GGUF_REPO = os.getenv("LLAMA_GGUF_REPO", "").strip() or "mradermacher/translategemma-12b-it-GGUF"
LLAMA_GGUF_FILE = os.getenv("LLAMA_GGUF_FILE", "").strip() or "translategemma-12b-it.Q8_0.gguf"
# Context window: TranslateGemma's 2048 input tokens plus the output budget.
LLAMA_CTX = _env_int("LLAMA_CTX", 3072, minimum=512)
# The model runs fully on the GPU; CPU threads only feed it. Few threads and no
# busy-wait polling leave the cores to the CPU TTS.
LLAMA_THREADS = _env_int("LLAMA_THREADS", 1)
LLAMA_STARTUP_SECONDS = _env_positive_float("LLAMA_STARTUP_SECONDS", 900.0)
LLAMA_SERVER_LOG = os.getenv("LLAMA_SERVER_LOG", "").strip() or "llama-server.log"
# llama-server --spec-type, e.g. draft-mtp for a GGUF that carries its model's
# multi-token-prediction head (Qwen3.8). With greedy decoding the output is
# unchanged; only decoding gets faster. Empty disables speculative decoding.
LLAMA_SPEC_TYPE = os.getenv("LLAMA_SPEC_TYPE", "").strip()
if LLAMA_SPEC_TYPE == "draft-mtp" and TRANSLATION_BACKEND == "translategemma":
    logger.warning("TranslateGemma has no multi-token-prediction head; ignoring LLAMA_SPEC_TYPE=draft-mtp.")
    LLAMA_SPEC_TYPE = ""
# CPU threads for PyTorch's CPU ops (VAD, feature extraction); 0 = PyTorch default.
TORCH_CPU_THREADS = _env_int("TORCH_CPU_THREADS", 0, minimum=0)
# Context-sensitive sermon prompt for chat/qwen; TranslateGemma uses examples
# instead. A non-empty TRANSLATION_SYSTEM_PROMPT replaces the default.
TRANSLATION_SYSTEM_PROMPT = os.getenv("TRANSLATION_SYSTEM_PROMPT", "").strip() or (
    "You are an expert Islamic scholar and translator specialising in Classical "
    "and Modern Standard Arabic (Fusha), Islamic jurisprudence (Fiqh), Qur'anic "
    "exegesis (Tafsir) and Friday sermons (Jumu'ah khutba). Your translations must "
    "reflect authentic Islamic understanding based on Qur'an, Hadith and scholarly "
    "consensus, not mere word-for-word rendering.\n"
    "\n"
    "FUNDAMENTAL RULES FOR ISLAMIC TEXTS:\n"
    "- Translate religious concepts through their Islamic meaning, not modern "
    "secular interpretations. Example: موضوع (waḍuʿ) in Islamic legal context means "
    "'abolished' or 'set aside', NOT 'revenge' or 'placed in the sense of revenge'.\n"
    "- في + noun (direct object) = 'regarding', 'concerning', 'in the matter of', "
    "NOT automatically 'beware of' or 'against'. في النساء = 'regarding the women' "
    "or 'in treatment of women', invoking duty to care, not prohibition.\n"
    "- Distinguish Jahiliyyah (pre-Islamic paganism) contexts carefully: the sermon "
    "cancels unjust practices, tribal bloodfeuds, and pagan customs. It does NOT "
    "seek revenge; it establishes Islamic justice over tribal vengeance.\n"
    "\n"
    "Context and discourse:\n"
    "- Read the current source together with earlier source/translation pairs. "
    "Use earlier turns to understand recurring themes, the speaker's argument, "
    "and Islamic rulings (ahkam) being discussed.\n"
    "- Prioritise the Arabic source absolutely. Use Qur'anic language patterns, "
    "legal tradition and scholarly consensus as evidence for meaning, not guesses.\n"
    "- Resolve ambiguous words through Islamic usage: if a word has both a secular "
    "and religious sense, check the sermon context (Jahiliyyah, justice, piety, "
    "women's rights, worship) to choose the Islamic reading.\n"
    "- Preserve negations absolutely: 'lā' (not) cannot become 'beware' or 'prohibition'. "
    "A cancellation of Jahiliyyah is a legal ruling, not an emotional reaction.\n"
    "\n"
    "Style and voice:\n"
    "- Preserve the solemn, authoritative register of a sermon addressing believers. "
    "The speaker teaches Islamic law and ethics; render this dignity in {tgt}.\n"
    "- Keep proper Islamic terms consistently: Allah (not God), Qur'an, Hadith, "
    "Sunna, Fiqh, Iman, Taqwa, Jahiliyyah, Khalifah. These are not mere foreign "
    "words; they carry Islamic meaning.\n"
    "- Render Qur'anic phrases in established {tgt} Islamic translation tradition. "
    "In German: 'Allahs Segen und Friede seien auf ihm' (not casual blessings).\n"
    "\n"
    "Streaming and uncertainty:\n"
    "- Input is short ASR fragments, possibly incomplete. If the current source "
    "stops mid-sentence, output nothing and wait for the next source message: it "
    "carries the continuation, and only the complete sentence is translated.\n"
    "- Never output a partial sentence and never end with an ellipsis or any "
    "continuation marker ('...', '…', '[...]', trailing dash). The translation "
    "must read as a finished {tgt} sentence.\n"
    "- Do NOT predict continuations, complete Qur'anic verses, or invent Islamic "
    "rulings.\n"
    "- If ambiguity remains after using context and Islamic sources, preserve it "
    "faithfully rather than choosing an unsupported reading.\n"
    "\n"
    "ASR artefacts (never translate, repeat or explain these):\n"
    "- An ayah/verse number in parentheses, e.g. '(12)' or '(٣)', is an ASR "
    "hallucination, not something the imam said. Leave it out of the translation.\n"
    "- An '@' symbol followed by Arabic noise is an ASR hallucination. Ignore the "
    "'@' and everything after it.\n"
    "\n"
    "Output:\n"
    "- Reply with the {tgt} translation only, no preamble, no trailing ellipsis, "
    "no commentary. Reflect authentic Islamic meaning grounded in Qur'an, Hadith "
    "and scholarly tradition."
).format_map({
    # Language names, not ISO codes: "Reply with German" steers a model, "de" barely.
    key: {"ar": "Arabic", "de": "German", "en": "English", "fr": "French", "es": "Spanish",
          "it": "Italian", "nl": "Dutch", "tr": "Turkish", "bs": "Bosnian", "sq": "Albanian",
          "ur": "Urdu", "fa": "Persian", "id": "Indonesian", "ms": "Malay",
          "ru": "Russian"}.get(code.lower(), code)
    for key, code in (("src", TRANSLATION_SOURCE_LANG), ("tgt", TRANSLATION_TARGET_LANG))
})
# How many previous (source, translation) pairs to send as chat context so the
# translator stays consistent across turns (0 disables the context). This is
# the only way a VAD fragment ever sees the discourse it belongs to, which
# matters most for pronouns and recurring names in a sermon. Every turn of
# context is re-prefilled on each request, so it trades latency for quality;
# 4 is a good balance, less for TranslateGemma's 2048-token input window.
# With llama.cpp the context grows to twice this and then drops the oldest
# half at once (see TranslationContext), so most prompts reuse the cached one.
TRANSLATION_CONTEXT_TURNS = _env_int("TRANSLATION_CONTEXT_TURNS", 4, minimum=0)
# Reasoning before each translation, for chat templates with a thinking mode
# (Qwen3.8): off, low, medium or xhigh. The reasoning is never captioned or
# spoken - only the text after </think> is - but every translation waits for it.
TRANSLATION_THINKING = os.getenv("TRANSLATION_THINKING", "").strip().lower() or "off"
if TRANSLATION_THINKING not in ("off", "low", "medium", "xhigh"):
    raise ValueError("TRANSLATION_THINKING must be off, low, medium or xhigh.")
# Tokens the reasoning may use on top of the translation budget. A reasoning
# that does not finish within them is discarded and the turn is translated
# again without thinking, so a turn is never lost to it.
TRANSLATION_THINKING_TOKENS = _env_int("TRANSLATION_THINKING_TOKENS", 1024)
# Fixed example pairs placed in front of every request as JSON [[source, target], ...].
# For TranslateGemma this is the ONLY way to set register and terminology at
# all: its official template hardcodes its own instruction and has no system
# role, so a prompt cannot reach it - a worked example can. These never rotate
# out and are never dropped when the input window gets tight.
TRANSLATION_SEED_CONTEXT = os.getenv("TRANSLATION_SEED_CONTEXT", "").strip()
# Terms the translation must use, as "wrong=right" pairs separated by commas.
# Applied to whole words only, so "Gott=Allah" rewrites "Gott" and leaves
# "Gottesdienst" alone. The deterministic net under the examples above: a
# model can be steered, but only a substitution guarantees a term.
TRANSLATION_GLOSSARY = os.getenv("TRANSLATION_GLOSSARY", "").strip()


def _parse_seed_context(raw: str) -> list[tuple[str, str]]:
    if not raw:
        return []
    try:
        pairs = json.loads(raw)
        seeds = [(str(source), str(target)) for source, target in pairs]
    except (ValueError, TypeError) as exc:
        raise ValueError(
            'TRANSLATION_SEED_CONTEXT must be JSON like [["source", "target"], ...]; '
            f"could not read it: {exc}"
        ) from exc
    if any(not source.strip() or not target.strip() for source, target in seeds):
        raise ValueError("TRANSLATION_SEED_CONTEXT contains an empty source or target.")
    return seeds


def _parse_glossary(raw: str) -> dict[str, str]:
    terms: dict[str, str] = {}
    for entry in raw.split(","):
        entry = entry.strip()
        if not entry:
            continue
        wrong, _, right = entry.partition("=")
        if not wrong.strip() or not right.strip():
            raise ValueError(f"TRANSLATION_GLOSSARY entry {entry!r} is not 'wrong=right'.")
        terms[wrong.strip()] = right.strip()
    return terms


SEED_CONTEXT = _parse_seed_context(TRANSLATION_SEED_CONTEXT)
GLOSSARY = _parse_glossary(TRANSLATION_GLOSSARY)
_GLOSSARY_RE = re.compile(
    r"\b(" + "|".join(re.escape(term) for term in sorted(GLOSSARY, key=len, reverse=True)) + r")\b"
) if GLOSSARY else None


def apply_glossary(text: str) -> str:
    """Enforces the configured terminology on whole words."""
    if _GLOSSARY_RE is None:
        return text
    return _GLOSSARY_RE.sub(lambda match: GLOSSARY[match.group(0)], text)


# Hard ceiling for generated tokens, shared by the ASR and the translator. The
# effective limit per request is derived from the input, so normal turns stop
# long before this; it only exists to stop a degenerate decode.
MAX_GEN_TOKENS = _env_int("MAX_GEN_TOKENS", 448)
# Tokens budgeted per second of audio for the ASR. Speech tops out around five
# words per second and Arabic script costs a few tokens per word, so 25 leaves
# a wide margin over real speech.
ASR_TOKENS_PER_SECOND = _env_int("ASR_TOKENS_PER_SECOND", 25)
# Output-token budget as a multiple of the source length for the translator.
TRANSLATION_TOKEN_RATIO = _env_positive_float("TRANSLATION_TOKEN_RATIO", 3.0)

# --- TTS -------------------------------------------------------------------
TTS_BACKEND = os.getenv("TTS_BACKEND", "phonon").strip().lower()
if TTS_BACKEND not in ("phonon", "xtts"):
    logger.warning("Invalid TTS_BACKEND=%r; using 'phonon' instead", TTS_BACKEND)
    TTS_BACKEND = "phonon"
# Phonon synthesises on the CPU, so by default its stage gets its own CPU
# scheduler instead of waiting for the GPU slot held by ASR/translation.
TTS_DEVICE = TTS_DEVICE or ("cpu" if TTS_BACKEND == "phonon" else "auto")

XTTS_MODEL_NAME = "tts_models/multilingual/multi-dataset/xtts_v2"
# Phonon (Gradium): 40M-parameter TTS that runs faster than real time on a CPU,
# so the TTS needs no GPU at all. The German checkpoint is gated on Hugging Face
# (accept its terms, then HF_TOKEN) and licensed CC BY-NC 4.0 - NOT for
# commercial use without an agreement with Gradium. Empty voice = model default.
PHONON_MODEL = os.getenv("PHONON_MODEL", "hf://gradium/phonon-40m-de").strip()
PHONON_VOICE = os.getenv("PHONON_VOICE", "").strip()
# CPU threads for Phonon's synthesis pool (0 = library default, i.e. all cores).
# Capping it keeps cores free for the VAD, ASR feeding and the event loop.
PHONON_THREADS = _env_int("PHONON_THREADS", 0, minimum=0)

# Speak each finished clause as soon as the translator has produced it instead
# of waiting for the full sentence. This is the single biggest win for
# time-to-first-audio; disable it if chunk boundaries hurt the prosody.
STREAM_TTS = _env_flag("STREAM_TTS", True)
# Minimum characters before the first / any later clause is handed to the TTS.
# The first chunk is deliberately short so audio starts early; later chunks are
# longer because the TTS sounds better with more context.
TTS_FIRST_CHUNK_CHARS = _env_int("TTS_FIRST_CHUNK_CHARS", 40)
TTS_CHUNK_CHARS = _env_int("TTS_CHUNK_CHARS", 110)
# Force a chunk break once the buffer gets this long, even without punctuation.
TTS_MAX_CHUNK_CHARS = _env_int("TTS_MAX_CHUNK_CHARS", 240)
# Never hand the TTS a fragment shorter than this: the TTS needs a few words of
# context and clips very short inputs.
TTS_MIN_CHUNK_CHARS = _env_int("TTS_MIN_CHUNK_CHARS", 25)

# --- Audio output ----------------------------------------------------------
AUDIO_SAMPLE_RATE = 24_000
AUDIO_FRAME_SAMPLES = AUDIO_SAMPLE_RATE // 50
# LiveKit buffer in front of the encoder. Small enough that our own backlog
# accounting stays accurate, large enough to survive a scheduling hiccup.
AUDIO_QUEUE_MS = _env_int("AUDIO_QUEUE_MS", 800)
# Silence inserted between two turns so they do not run into each other.
TURN_GAP_SECONDS = 0.12
# Falling behind is answered by speaking faster before anything is dropped: a
# listener tolerates a quicker interpreter, but a skipped sentence is content
# they never get back. Playout is compressed in time only, so the pitch is
# unchanged. 1.0 disables the catch-up and restores drop-only behaviour.
MAX_PLAYOUT_SPEED = _env_positive_float("MAX_PLAYOUT_SPEED", 1.25)
# Backlog at which the speed-up starts; it reaches MAX_PLAYOUT_SPEED at
# MAX_AUDIO_BACKLOG_SECONDS (or FULL_SPEEDUP_BACKLOG_SECONDS when dropping is off).
SPEEDUP_BACKLOG_SECONDS = _env_positive_float("SPEEDUP_BACKLOG_SECONDS", 2.0)
FULL_SPEEDUP_BACKLOG_SECONDS = _env_positive_float("FULL_SPEEDUP_BACKLOG_SECONDS", 10.0)
# Optional last resort: beyond this backlog the oldest unplayed turns are
# skipped. 0 (the default) never skips anything: every translation is played
# in order, however long the queue gets.
MAX_AUDIO_BACKLOG_SECONDS = _env_nonnegative_float("MAX_AUDIO_BACKLOG_SECONDS", 0.0)
# The ratio that actually decides whether the agent can keep up: seconds of
# synthesised German per second of Arabic speech. Above 1.0 the backlog grows
# no matter how fast the models are, so outliers are reported per turn.
OUTPUT_EXPANSION_WARNING = _env_positive_float("OUTPUT_EXPANSION_WARNING", 2.0)

# --- Scheduling ------------------------------------------------------------
# How many model calls may occupy the GPU at once. >1 lets the Python-side
# pre/post-processing of one stage overlap the CUDA kernels of another, which
# is where most of the pipelining win comes from on a single GPU.
GPU_CONCURRENCY = _env_int("GPU_CONCURRENCY", 2)
# Live Arabic captions while someone is still speaking. They are pure extra
# GPU work on the critical path's budget, so they only ever run when the
# ASR -> translation -> TTS path is completely idle.
INTERIM_CAPTIONS = _env_flag("INTERIM_CAPTIONS", True)

PRIO_SPEECH = 0  # TTS: closest to the listener's ear, an underrun is audible
PRIO_TURN = 1  # final ASR and translation
PRIO_INTERIM = 8  # best-effort live captions
PRIO_CRITICAL_MAX = PRIO_TURN

# --- Segmentation ----------------------------------------------------------
SAMPLE_RATE = 16_000
VAD_CHUNK = 512  # Silero VAD requires exactly 32 ms windows at 16 kHz
CHUNK_SECONDS = VAD_CHUNK / SAMPLE_RATE
SPEECH_START_PROB = 0.5
SPEECH_KEEP_PROB = 0.35
# Trailing silence that ends an utterance once it already contains a full
# clause (env END_SILENCE_SECONDS, default 0.4 s).
END_SILENCE_SECONDS = _env_positive_float("END_SILENCE_SECONDS", 0.4)
END_SILENCE_CHUNKS = round(END_SILENCE_SECONDS / CHUNK_SECONDS)
# A speaker pausing for effect mid-sentence must not end the utterance: below
# MIN_SENTENCE_SECONDS of actual speech, a much longer pause is required before
# the segment is closed. Fragmenting sentences is expensive twice over - the
# translator loses the context it needs, and every extra turn pays the TTS
# engine's fixed per-call cost, which is what pushes synthesis past real time.
MIN_SENTENCE_SECONDS = _env_positive_float("MIN_SENTENCE_SECONDS", 2.5)
SHORT_SEGMENT_SILENCE_SECONDS = _env_positive_float("SHORT_SEGMENT_SILENCE_SECONDS", 1.0)
SHORT_SEGMENT_SILENCE_CHUNKS = round(SHORT_SEGMENT_SILENCE_SECONDS / CHUNK_SECONDS)
PRE_ROLL_CHUNKS = round(0.25 / CHUNK_SECONDS)
TAIL_CHUNKS = round(0.15 / CHUNK_SECONDS)
MIN_SPEECH_CHUNKS = round(0.25 / CHUNK_SECONDS)
# Env MAX_UTTERANCE_SECONDS: longest utterance (seconds) sent to the ASR.
MAX_UTTERANCE_SECONDS = _env_positive_float("MAX_UTTERANCE_SECONDS", 12.0)
MAX_UTTERANCE_CHUNKS = round(MAX_UTTERANCE_SECONDS / CHUNK_SECONDS)
SPLIT_SEARCH_CHUNKS = round(2.0 / CHUNK_SECONDS)
INTERIM_STEP_CHUNKS = round(0.6 / CHUNK_SECONDS)

# --- Sentence assembly -----------------------------------------------------
# A VAD segment is not a sentence: a forced split at MAX_UTTERANCE_SECONDS, a
# speaker's pause before a clause or the ASR's own cut can leave a fragment
# that ends on "wa", "fi", "alladhi" or a comma. Translated alone, such a
# fragment gets a guessed meaning. With assembly on, an incomplete fragment is
# held and merged with its continuation; only the assembled text is translated.
SENTENCE_ASSEMBLY = _env_flag("SENTENCE_ASSEMBLY", True)
# How long an incomplete fragment waits for its continuation once the speaker
# is silent and nothing of theirs is left in the ASR. Then it is translated as is.
SENTENCE_HOLD_SECONDS = _env_positive_float("SENTENCE_HOLD_SECONDS", 2.0)
# Upper bound for merged speech: beyond it the text is translated even if it
# still looks unfinished, so latency and the translator's input stay bounded.
MAX_SENTENCE_SECONDS = _env_positive_float("MAX_SENTENCE_SECONDS", 30.0)
# Fewer words than this (without a sentence-final mark) are not enough to
# translate on their own and wait for more.
TRANSLATION_MIN_WORDS = _env_int("TRANSLATION_MIN_WORDS", 3)

_utterance_counter = itertools.count()
_boot_id = secrets.token_hex(3)


def new_utterance_id() -> str:
    # Unique across bot restarts so the browser never overwrites old lines.
    return f"{_boot_id}-{next(_utterance_counter)}"


# ---------------------------------------------------------------------------
# Speech segmentation
# ---------------------------------------------------------------------------


class Segmenter:
    """Splits a continuous audio stream into utterances using Silero VAD.

    Runs on a worker thread, never on the event loop. Not thread-safe: every
    speaker owns one instance plus one thread.
    """

    def __init__(self) -> None:
        self.vad = load_silero_vad()
        self.pending = np.empty(0, dtype=np.float32)
        self.pre_roll: collections.deque[np.ndarray] = collections.deque(maxlen=PRE_ROLL_CHUNKS)
        self.chunks: list[np.ndarray] = []
        self.probs: list[float] = []
        self.speaking = False
        self.silent_chunks = 0
        self.speech_chunks = 0
        # Parallel to the list the last feed() returned: True where the segment
        # was split at MAX_UTTERANCE_SECONDS, i.e. most likely mid-sentence.
        self.forced_cuts: list[bool] = []
        # Cached concatenation of self.chunks so repeated interim snapshots do
        # not re-copy the whole utterance every time (that was quadratic).
        self._snapshot: np.ndarray | None = None

    @property
    def size(self) -> int:
        return len(self.chunks)

    def snapshot(self) -> np.ndarray:
        if self._snapshot is None or self._snapshot.size != self.size * VAD_CHUNK:
            self._snapshot = np.concatenate(self.chunks) if self.chunks else np.empty(0, dtype=np.float32)
        return self._snapshot

    def _append(self, chunk: np.ndarray, prob: float) -> None:
        self.chunks.append(chunk)
        self.probs.append(prob)
        if prob >= SPEECH_KEEP_PROB:
            self.speech_chunks += 1
        self._snapshot = None

    def _silence_needed(self) -> int:
        """Trailing silence (in VAD chunks) required to end the current segment.

        A segment that already holds a full clause ends on a short pause, which
        keeps latency low. A short segment needs a much longer pause, because a
        mid-sentence breath must not be mistaken for the end of a sentence.
        """
        if self.speech_chunks * CHUNK_SECONDS >= MIN_SENTENCE_SECONDS:
            return END_SILENCE_CHUNKS
        return max(END_SILENCE_CHUNKS, SHORT_SEGMENT_SILENCE_CHUNKS)

    @torch.inference_mode()
    def feed(self, pcm: np.ndarray) -> list[np.ndarray | None]:
        """Adds audio and returns finished utterances (None = too short to be speech)."""
        self.pending = np.concatenate((self.pending, pcm)) if self.pending.size else pcm
        finished: list[np.ndarray | None] = []
        self.forced_cuts = []

        offset = 0
        while self.pending.size - offset >= VAD_CHUNK:
            chunk = self.pending[offset:offset + VAD_CHUNK].copy()
            offset += VAD_CHUNK
            prob = float(self.vad(torch.from_numpy(chunk), SAMPLE_RATE))

            if not self.speaking:
                if prob < SPEECH_START_PROB:
                    self.pre_roll.append(chunk)
                    continue
                self.speaking = True
                self.chunks = list(self.pre_roll)
                self.probs = [0.0] * len(self.chunks)
                self.speech_chunks = 0
                self._snapshot = None
                self.pre_roll.clear()
                self.silent_chunks = 0

            self._append(chunk, prob)
            self.silent_chunks = 0 if prob >= SPEECH_KEEP_PROB else self.silent_chunks + 1

            if self.silent_chunks >= self._silence_needed():
                end = self.size - self.silent_chunks + TAIL_CHUNKS
                self.pre_roll.extend(self.chunks[end:])
                finished.append(self._cut(end))
                self.forced_cuts.append(False)
                self.speaking = False
            elif self.size >= MAX_UTTERANCE_CHUNKS:
                # Split long speech at the quietest moment of the last seconds, not mid-word.
                window = self.probs[-SPLIT_SEARCH_CHUNKS:]
                end = self.size - len(window) + int(np.argmin(window)) + 1
                finished.append(self._cut(end))
                self.forced_cuts.append(True)
                self.silent_chunks = 0
        self.pending = self.pending[offset:]
        return finished

    def flush(self) -> np.ndarray | None:
        if not self.speaking:
            return None
        self.speaking = False
        return self._cut(self.size)

    def _cut(self, end: int) -> np.ndarray | None:
        """Returns the first `end` chunks as an utterance and keeps the rest."""
        head_chunks, head_probs = self.chunks[:end], self.probs[:end]
        self.chunks, self.probs = self.chunks[end:], self.probs[end:]
        self.speech_chunks = sum(p >= SPEECH_KEEP_PROB for p in self.probs)
        self._snapshot = None
        if sum(p >= SPEECH_KEEP_PROB for p in head_probs) < MIN_SPEECH_CHUNKS:
            return None
        return np.concatenate(head_chunks)


class SpeakerStream:
    """One participant: a VAD thread plus the state the pipeline needs.

    The LiveKit audio callback only drops raw PCM into a queue; all VAD work
    happens on a dedicated thread so the event loop stays free to run the
    pipeline stages. The thread drains every frame that arrived in the meantime
    in one batch, which keeps up even if the loop was blocked for a moment.
    """

    _STOP = object()

    def __init__(self, identity: str, loop: asyncio.AbstractEventLoop, on_utterance) -> None:
        self.identity = identity
        self.utterance_id = new_utterance_id()
        self._loop = loop
        self._on_utterance = on_utterance
        self._inbox: queue.SimpleQueue = queue.SimpleQueue()
        self._lock = threading.Lock()
        self._segmenter: Segmenter | None = None
        # Published by the VAD thread, read by the interim worker.
        self.speaking = False
        self.pending_chunks = 0
        self.pending_speech_chunks = 0
        self._thread = threading.Thread(target=self._run, name=f"vad-{identity}", daemon=True)
        self._thread.start()

    def push(self, pcm: np.ndarray) -> None:
        self._inbox.put(pcm)

    def close(self) -> None:
        self._inbox.put(self._STOP)

    def snapshot(self) -> np.ndarray | None:
        """Thread-safe copy of the audio received for the current utterance."""
        with self._lock:
            if self._segmenter is None or not self._segmenter.speaking:
                return None
            return self._segmenter.snapshot()

    def next_utterance(self) -> None:
        self.utterance_id = new_utterance_id()

    def _run(self) -> None:
        segmenter = Segmenter()
        with self._lock:
            self._segmenter = segmenter
        try:
            while True:
                item = self._inbox.get()
                if item is self._STOP:
                    break
                batch = [item]
                stopped = False
                while True:
                    try:
                        nxt = self._inbox.get_nowait()
                    except queue.Empty:
                        break
                    if nxt is self._STOP:
                        stopped = True
                        break
                    batch.append(nxt)
                pcm = batch[0] if len(batch) == 1 else np.concatenate(batch)
                with self._lock:
                    finished = segmenter.feed(pcm)
                    forced = list(segmenter.forced_cuts)
                    self.speaking = segmenter.speaking
                    self.pending_chunks = segmenter.size
                    self.pending_speech_chunks = segmenter.speech_chunks
                for audio, forced_cut in zip(finished, forced):
                    self._emit(audio, forced_cut)
                if stopped:
                    break
            with self._lock:
                tail = segmenter.flush()
                self.speaking = False
            if tail is not None:
                self._emit(tail)
        except Exception:  # noqa: BLE001 - a dead VAD thread must be visible
            logger.exception("VAD thread for %s crashed", self.identity)

    def _emit(self, audio: np.ndarray | None, forced_cut: bool = False) -> None:
        self._loop.call_soon_threadsafe(self._on_utterance, self, audio, time.monotonic(), forced_cut)


# ---------------------------------------------------------------------------
# GPU scheduling
# ---------------------------------------------------------------------------


class GpuScheduler:
    """Priority admission control for the single shared GPU.

    A bounded number of model calls may run at once: CUDA interleaves their
    kernels and the Python-side pre/post-processing of one stage overlaps the
    kernels of another, while the bound keeps activation memory from spiking
    into an OOM. Waiters are served by priority, so a best-effort live caption
    can never delay the ASR -> translation -> TTS path of a finished utterance.
    """

    def __init__(self, concurrency: int) -> None:
        self._slots = max(1, concurrency)
        self._active = 0
        self._waiting: list[tuple[int, int, asyncio.Future]] = []
        self._seq = itertools.count()
        self.critical_inflight = 0

    @property
    def busy(self) -> bool:
        return self.critical_inflight > 0 or bool(self._waiting)

    @contextlib.asynccontextmanager
    async def reserve(self, priority: int):
        await self._acquire(priority)
        critical = priority <= PRIO_CRITICAL_MAX
        if critical:
            self.critical_inflight += 1
        try:
            yield
        finally:
            if critical:
                self.critical_inflight -= 1
            self._release()

    async def run(self, priority: int, func, *args):
        """Runs a blocking model call on a worker thread under a GPU slot."""
        async with self.reserve(priority):
            return await asyncio.to_thread(func, *args)

    async def _acquire(self, priority: int) -> None:
        if self._active < self._slots and not self._waiting:
            self._active += 1
            return
        future = asyncio.get_running_loop().create_future()
        heapq.heappush(self._waiting, (priority, next(self._seq), future))
        try:
            await future
        except asyncio.CancelledError:
            if future.done() and not future.cancelled():
                # The slot was handed over right before the cancellation
                # arrived; give it back instead of leaking it.
                self._release()
            raise

    def _release(self) -> None:
        while self._waiting:
            _, _, future = heapq.heappop(self._waiting)
            if not future.done():
                future.set_result(None)  # hands the slot over, _active unchanged
                return
        self._active -= 1


# ---------------------------------------------------------------------------
# Model loading helpers
# ---------------------------------------------------------------------------


def pick_device_dtype(requested: str = "auto") -> tuple[torch.dtype, str]:
    if requested == "cpu":
        return torch.float32, "cpu"
    if requested == "auto" and not torch.cuda.is_available():
        logger.warning("No GPU found; this stage runs on the CPU and may be slow.")
        return torch.float32, "cpu"
    device = "cuda:0" if requested in ("auto", "cuda") else requested
    if not re.fullmatch(r"cuda:\d+", device):
        raise ValueError(f"Invalid device {requested!r}; use auto, cpu, or cuda:N.")
    index = int(device.split(":")[1])
    if not torch.cuda.is_available() or index >= torch.cuda.device_count():
        raise RuntimeError(f"Requested {device}, but this runtime does not expose that GPU.")
    major, _ = torch.cuda.get_device_capability(index)
    # A T4 is sm_75 and has no bf16 tensor cores, so fp16 is the fast path there.
    return (torch.bfloat16 if major >= 8 else torch.float16), f"cuda:{index}"


def _dtype_kwargs(dtype) -> dict:
    """`dtype=` on transformers >= 4.56, `torch_dtype=` on older releases."""
    import transformers

    parts = transformers.__version__.split(".")
    major = int(parts[0])
    minor = int(parts[1]) if len(parts) > 1 else 0
    if major > 4 or (major == 4 and minor >= 56):
        return {"dtype": dtype}
    return {"torch_dtype": dtype}


def load_with_sdpa(loader, name: str, **kwargs):
    """Loads a model with SDPA attention, retrying without it if unsupported."""
    try:
        return loader.from_pretrained(name, attn_implementation="sdpa", **kwargs)
    except (ValueError, ImportError) as exc:
        if "attn_implementation" not in str(exc) and "scaled_dot_product" not in str(exc):
            raise
        logger.info("%s has no SDPA kernel; falling back to the eager attention.", name)
        return loader.from_pretrained(name, **kwargs)


def _four_bit_config(dtype):
    from transformers import BitsAndBytesConfig

    return BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=dtype,
    )


def _vram_report(stage: str, device: str = "cuda:0") -> None:
    if not torch.cuda.is_available() or device == "cpu":
        return
    index = int(device.split(":")[1])
    free, total = torch.cuda.mem_get_info(index)
    logger.info("VRAM after %s on %s: %.1f GiB used of %.1f GiB", stage, device,
                (total - free) / 2**30, total / 2**30)


def _is_oom(exc: BaseException) -> bool:
    return isinstance(exc, torch.cuda.OutOfMemoryError) or "out of memory" in str(exc).lower()


def _device_map(device: str):
    """Explicit single-device placement.

    device_map="auto" silently offloads layers to the CPU when VRAM looks
    tight and then runs an order of magnitude slower; an explicit map either
    fits on the GPU or raises an OOM we can react to.
    """
    return {"": int(device.split(":")[1])} if device != "cpu" else {"": "cpu"}


def _bf16_works(device: str) -> bool:
    """Runs a real bfloat16 matmul; GPUs without bf16 tensor cores may emulate it."""
    try:
        probe = torch.ones((16, 16), dtype=torch.bfloat16, device=device)
        return bool(torch.isfinite(probe @ probe).all().item())
    except Exception:  # noqa: BLE001 - any failure means "not usable"
        logger.debug("bfloat16 probe failed on %s", device, exc_info=True)
        return False


def translation_dtype(default, device: str):
    """Translator activation dtype; see TRANSLATION_DTYPE."""
    if TRANSLATION_DTYPE != "auto":
        if TRANSLATION_DTYPE not in ("float16", "bfloat16", "float32"):
            raise ValueError("TRANSLATION_DTYPE must be auto, float16, bfloat16, or float32.")
        return getattr(torch, TRANSLATION_DTYPE)
    if TRANSLATION_BACKEND != "translategemma" or device == "cpu" or default != torch.float16:
        return default
    # Unsloth documents that Gemma 3 (1B-27B) activations exceed float16's range
    # on T4-class GPUs. bfloat16 has float32's range; without bf16 tensor cores
    # it is slower but correct.
    if _bf16_works(device):
        logger.info("TranslateGemma: using bfloat16 instead of float16 (Gemma 3 overflows float16).")
        return torch.bfloat16
    logger.warning("bfloat16 is not usable on %s; TranslateGemma falls back to float32 "
                   "(more VRAM, slower).", device)
    return torch.float32


def stage_schedulers() -> tuple[GpuScheduler, GpuScheduler, GpuScheduler]:
    """Share admission slots only between stages on the same device."""
    devices = [pick_device_dtype(value)[1] for value in
               (ASR_DEVICE, TRANSLATION_DEVICE, TTS_DEVICE)]
    schedulers = {device: GpuScheduler(GPU_CONCURRENCY) for device in set(devices)}
    return schedulers[devices[0]], schedulers[devices[1]], schedulers[devices[2]]


def pin_cuda_device() -> None:
    """Makes the ASR GPU the calling thread's current CUDA device (llamacpp engine).

    The current CUDA device is per thread and defaults to 0. An unpinned CUDA
    call would then create a stray context of a few hundred MiB on GPU 0,
    which llama-server fills almost completely. Runs as the initializer of
    every model worker thread.
    """
    if TRANSLATION_ENGINE != "llamacpp" or not torch.cuda.is_available():
        return
    try:
        device = pick_device_dtype(ASR_DEVICE)[1]
        if device not in ("cpu", pick_device_dtype(TRANSLATION_DEVICE)[1]):
            torch.cuda.set_device(int(device.split(":")[1]))
    except Exception:  # noqa: BLE001 - invalid placement is reported by prepare_models
        logger.debug("Could not pin the CUDA device", exc_info=True)


# ---------------------------------------------------------------------------
# ASR
# ---------------------------------------------------------------------------


class AsrEngine:
    """Cohere Transcribe Arabic. Blocking calls, serialised by its own lock."""

    topic = TRANSCRIPT_TOPIC

    def __init__(self, dtype, device: str) -> None:
        from transformers import AutoProcessor, CohereAsrForConditionalGeneration

        load_kwargs: dict = {"device_map": _device_map(device)}
        if HF_TOKEN:
            load_kwargs["token"] = HF_TOKEN
        if COHERE_4BIT:
            load_kwargs["quantization_config"] = _four_bit_config(dtype)
        else:
            load_kwargs.update(_dtype_kwargs(dtype))
        try:
            self.processor = AutoProcessor.from_pretrained(COHERE_MODEL_NAME, token=HF_TOKEN)
            self.model = load_with_sdpa(
                CohereAsrForConditionalGeneration, COHERE_MODEL_NAME, **load_kwargs
            )
        except Exception as exc:  # noqa: BLE001 - wrapped with actionable guidance below
            raise RuntimeError(
                "Could not load the Cohere model: "
                f"{exc}. The repo is gated: accept the terms on huggingface.co and "
                "set HF_TOKEN in the .env."
            ) from exc
        self.model.eval()
        self.model.generation_config.use_cache = True
        self._lock = threading.Lock()

    def transcribe(self, audio: np.ndarray) -> str:
        seconds = audio.size / SAMPLE_RATE
        # Budget generously: speech tops out around five words per second and
        # Arabic script costs a few tokens per word, so this only ever stops a
        # hallucinating decode - it must never clip a normal transcript.
        budget = min(MAX_GEN_TOKENS, int(seconds * ASR_TOKENS_PER_SECOND) + 48)
        with self._lock:
            inputs = self.processor(
                audio, sampling_rate=SAMPLE_RATE, return_tensors="pt", language=COHERE_LANGUAGE
            )
            inputs = inputs.to(self.model.device, dtype=self.model.dtype)
            with torch.inference_mode():
                start = time.perf_counter()
                outputs = self.model.generate(**inputs, max_new_tokens=budget, do_sample=False)
            ms = (time.perf_counter() - start) * 1000
            decoded = self.processor.decode(outputs, skip_special_tokens=True)
        if isinstance(decoded, list):
            decoded = decoded[0] if decoded else ""
        # Encoder-decoder ASR models have no input_ids (audio features only) and
        # generate() returns decoder tokens only; decoder-only models prepend the
        # prompt, so subtract its length when present.
        input_ids = inputs.get("input_ids")
        prompt_len = input_ids.shape[1] if input_ids is not None else 0
        generated = outputs.shape[1] - prompt_len
        if generated >= budget:
            logger.warning(
                "ASR hit its %d-token budget for %.1f s of audio - the transcript is cut off. "
                "Raise MAX_GEN_TOKENS or ASR_TOKENS_PER_SECOND.",
                budget, seconds,
            )
        logger.debug("ASR %.0f ms for %.1f s audio (%d tokens)", ms, seconds, generated)
        return decoded.strip()


# ---------------------------------------------------------------------------
# Translation
# ---------------------------------------------------------------------------


def load_chat_template(owner, load_kwargs: dict) -> None:
    """Sets owner.backend/.processor/.tokenizer from TRANSLATION_MODEL."""
    from transformers import AutoProcessor, AutoTokenizer

    owner.backend = TRANSLATION_BACKEND
    if owner.backend == "translategemma":
        owner.processor = AutoProcessor.from_pretrained(TRANSLATION_MODEL, **load_kwargs)
        owner.tokenizer = owner.processor.tokenizer
    else:
        owner.tokenizer = AutoTokenizer.from_pretrained(TRANSLATION_MODEL, **load_kwargs)
    if TRANSLATION_THINKING != "off" and not uses_thinking(owner):
        logger.warning("TRANSLATION_THINKING=%s is ignored: the chat template of %s has no thinking "
                       "mode.", TRANSLATION_THINKING, TRANSLATION_MODEL)


def uses_thinking(owner) -> bool:
    """Whether this translator reasons before it answers (TRANSLATION_THINKING)."""
    if TRANSLATION_THINKING == "off" or owner.backend == "translategemma":
        return False
    return "enable_thinking" in (getattr(owner.tokenizer, "chat_template", None) or "")


# TranslateGemma's documented input context, shared by every model size.
GEMMA_MAX_INPUT_TOKENS = 2048
# Cleared once if the installed template refuses earlier turns, so a template
# change downgrades to context-free translation instead of killing every turn.
_gemma_context_supported = True
_gemma_context_error = ""


def _gemma_messages(text: str, context: list[tuple[str, str]]) -> list[dict]:
    """TranslateGemma chat turns: its template knows only user and assistant.

    The discourse context is therefore carried as previously translated turns
    rather than as a prompt - which is the whole point for a sermon, where
    pronouns and recurring names only resolve against what came before.
    """
    def request(source: str) -> dict:
        return {
            "role": "user",
            "content": [{
                "type": "text",
                "source_lang_code": TRANSLATION_SOURCE_LANG,
                "target_lang_code": TRANSLATION_TARGET_LANG,
                "text": source,
            }],
        }

    messages: list[dict] = []
    for previous_source, previous_target in [*SEED_CONTEXT, *context]:
        messages.append(request(previous_source))
        # Its template rejects a content list on the assistant role.
        messages.append({"role": "assistant", "content": previous_target})
    messages.append(request(text))
    return messages


def _gemma_prompt(owner, messages: list[dict]):
    """Renders the official template, then tokenizes - deliberately in two steps.

    The processor's tokenizing path scans every message for images and assumes
    each content is a list of dicts, while TranslateGemma's own template
    requires the assistant role to carry a plain string. Rendering text-only is
    the only way to satisfy both, and this agent never sends an image anyway.
    """
    prompt = owner.processor.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True,
    )
    bos = getattr(owner.tokenizer, "bos_token", None)
    return owner.tokenizer(
        prompt, add_special_tokens=not (bos and prompt.startswith(bos)), return_tensors="pt",
    )


def _gemma_inputs(owner, text: str, context: list[tuple[str, str]]):
    """Token ids for TranslateGemma, with as much context as its input window fits."""
    global _gemma_context_supported, _gemma_context_error

    history = list(context) if _gemma_context_supported else []
    while True:
        try:
            inputs = _gemma_prompt(owner, _gemma_messages(text, history))
        except Exception as exc:  # noqa: BLE001 - without context this is a real failure
            if not history:
                raise
            _gemma_context_error = f"{type(exc).__name__}: {exc}"
            logger.warning("TranslateGemma's chat template rejected the earlier turns (%s); "
                           "translating each turn in isolation from now on.",
                           _gemma_context_error, exc_info=True)
            _gemma_context_supported = False
            history = []
            continue
        if inputs["input_ids"].shape[1] <= GEMMA_MAX_INPUT_TOKENS:
            return inputs
        if not history:
            raise ValueError(
                "TranslateGemma input exceeds its documented 2048-token input context. "
                "Shorten MAX_UTTERANCE_SECONDS; source text was not truncated."
            )
        history.pop(0)  # the oldest context turn is the cheapest thing to lose


def chat_inputs(owner, text: str, context: list[tuple[str, str]], thinking: bool = False):
    """Prompt token ids (with attention mask) on the CPU, from the official template."""
    if owner.backend == "translategemma":
        return _gemma_inputs(owner, text, context)
    messages: list[dict[str, str]] = []
    if TRANSLATION_SYSTEM_PROMPT:
        messages.append({"role": "system", "content": TRANSLATION_SYSTEM_PROMPT})
    # Interleaved source/translation pairs. Sending all sources first and
    # all translations afterwards (as an earlier version did) destroys the
    # few-shot pattern and measurably degrades the output.
    for previous_source, previous_target in [*SEED_CONTEXT, *context]:
        messages.append({"role": "user", "content": previous_source})
        messages.append({"role": "assistant", "content": previous_target})
    messages.append({"role": "user", "content": text})
    # Without thinking, enable_thinking=False makes the template close an empty
    # reasoning block in the prompt, so the model answers at once instead of
    # spending the output budget on reasoning. With thinking, the template opens
    # the block and ThinkingFilter keeps the reasoning out of the translation.
    # Templates without a thinking mode ignore both kwargs.
    template_kwargs: dict = {"enable_thinking": thinking}
    if thinking:
        template_kwargs["reasoning_effort"] = TRANSLATION_THINKING
    return owner.tokenizer.apply_chat_template(
        messages,
        tokenize=True,
        add_generation_prompt=True,
        return_dict=True,
        return_tensors="pt",
        **template_kwargs,
    )


def translation_budget(source_tokens: int, thinking: bool = False) -> int:
    # German can be noticeably longer than the Arabic source, so budget
    # generously: this cap exists to stop a degenerate repetition loop,
    # not to shorten a legitimate translation.
    budget = max(64, min(MAX_GEN_TOKENS, int(source_tokens * TRANSLATION_TOKEN_RATIO) + 48))
    return budget + TRANSLATION_THINKING_TOKENS if thinking else budget


class ThinkingFilter:
    """Passes on only the answer: the text after the model's </think>.

    The reasoning is kept here (for the debug log) and never reaches the
    captions or the speech. Without thinking the whole output is the answer.
    """

    END = "</think>"

    def __init__(self, emit, thinking: bool) -> None:
        self.emit = emit
        self.answering = not thinking
        self.started = not thinking
        self.reasoning = ""

    def __call__(self, piece: str) -> None:
        if not self.answering:
            self.reasoning += piece
            reasoning, end, answer = self.reasoning.partition(self.END)
            if not end:
                return
            self.reasoning, self.answering, piece = reasoning, True, answer
        if not self.started:
            # The template puts a blank line between </think> and the answer.
            piece = piece.lstrip()
            if not piece:
                return
            self.started = True
        self.emit(piece)


def stream_translation(translator, text: str, context: list[tuple[str, str]], emit) -> None:
    """Runs translator.generate() and forwards only the answer to `emit`."""
    thinking = uses_thinking(translator)
    answer = ThinkingFilter(emit, thinking)
    translator.generate(text, context, answer, thinking)
    if answer.answering:
        if thinking:
            logger.debug("Reasoning (%d chars): %s", len(answer.reasoning), answer.reasoning.strip())
        return
    logger.warning("The reasoning did not finish within TRANSLATION_THINKING_TOKENS=%d; translating "
                   "this turn again without thinking. Raise TRANSLATION_THINKING_TOKENS or lower "
                   "TRANSLATION_THINKING.", TRANSLATION_THINKING_TOKENS)
    translator.generate(text, context, ThinkingFilter(emit, False), False)


class Translator:
    """Qwen3 or TranslateGemma translator with token streaming.

    Streaming matters more than raw tokens/second here: the pipeline can start
    speaking the first clause while the rest is still being generated.
    """

    def __init__(self, dtype, device: str) -> None:
        load_kwargs: dict = {}
        if HF_TOKEN:
            load_kwargs["token"] = HF_TOKEN
        load_chat_template(self, load_kwargs)
        self.quantized = TRANSLATION_4BIT
        self.dtype = dtype
        # Set by stream(): True when the last request ran into its token budget.
        self.last_hit_budget = False
        if TRANSLATION_4BIT:
            self.model = self._load(dtype, device, load_kwargs, four_bit=True)
        else:
            try:
                self.model = self._load(dtype, device, load_kwargs, four_bit=False)
            except Exception as exc:  # noqa: BLE001 - only OOM is recoverable
                if not _is_oom(exc):
                    raise
                logger.warning(
                    "%s does not fit next to the ASR and TTS models in fp16/bf16 (%s); falling back to "
                    "4-bit. 4-bit decodes slower and translates slightly worse - use a GPU with "
                    "more VRAM or set COHERE_4BIT=1 to free headroom.",
                    TRANSLATION_MODEL,
                    exc.__class__.__name__,
                )
                self.quantized = True
            if self.quantized:
                # Leave the exception scope before retrying: its traceback can
                # retain tensors from the failed full-precision load.
                torch.cuda.empty_cache()
                self.model = self._load(dtype, device, load_kwargs, four_bit=True)
        self.model.eval()
        self.model.generation_config.use_cache = True
        self._lock = threading.Lock()

    @staticmethod
    def _load(dtype, device: str, load_kwargs: dict, four_bit: bool):
        from transformers import AutoModelForCausalLM, AutoModelForImageTextToText

        extra = _dtype_kwargs(dtype)
        if four_bit:
            extra["quantization_config"] = _four_bit_config(dtype)
        return load_with_sdpa(
            AutoModelForImageTextToText if TRANSLATION_BACKEND == "translategemma" else AutoModelForCausalLM,
            TRANSLATION_MODEL,
            device_map=_device_map(device),
            **extra,
            **load_kwargs,
        )

    def _build_inputs(self, text: str, context: list[tuple[str, str]], thinking: bool = False):
        return chat_inputs(self, text, context, thinking).to(self.model.device)

    def stream(self, text: str, context: list[tuple[str, str]], emit) -> None:
        """Generates the translation and calls `emit(piece)` for each new piece of it."""
        stream_translation(self, text, context, emit)

    def generate(self, text: str, context: list[tuple[str, str]], emit, thinking: bool = False) -> None:
        """One generation; `emit` receives every piece, including any reasoning."""
        from transformers import TextIteratorStreamer

        with self._lock:
            inputs = self._build_inputs(text, context, thinking)
            input_len = inputs["input_ids"].shape[1]
            source_tokens = len(self.tokenizer(text)["input_ids"])
            budget = translation_budget(source_tokens, thinking)
            streamer = TextIteratorStreamer(
                self.tokenizer, skip_prompt=True, skip_special_tokens=True, timeout=120.0
            )
            error: list[BaseException] = []
            produced: list[int] = []

            def generate() -> None:
                try:
                    with torch.inference_mode():
                        output = self.model.generate(
                            **inputs,
                            max_new_tokens=budget,
                            do_sample=False,
                            repetition_penalty=1.05,
                            streamer=streamer,
                        )
                    produced.append(output.shape[1] - input_len)
                except BaseException as exc:  # noqa: BLE001 - re-raised on the caller's thread
                    error.append(exc)
                    streamer.end()

            worker = threading.Thread(target=generate, name="translator-generate", daemon=True)
            worker.start()
            try:
                for piece in streamer:
                    if piece:
                        emit(piece)
            finally:
                worker.join()
            if error:
                raise error[0]
            self.last_hit_budget = bool(produced and produced[0] >= budget)
            if self.last_hit_budget:
                logger.warning(
                    "Translation hit its %d-token budget for a %d-token source - the output is "
                    "cut off. Raise TRANSLATION_TOKEN_RATIO or MAX_GEN_TOKENS.",
                    budget, source_tokens,
                )

    def translate(self, text: str, context: list[tuple[str, str]] = ()) -> str:
        parts: list[str] = []
        self.stream(text, list(context), parts.append)
        return "".join(parts).strip()


def _physical_gpu(device: str) -> str:
    """The CUDA_VISIBLE_DEVICES entry behind a cuda:N index of this process."""
    index = int(device.split(":")[1])
    visible = [item.strip() for item in os.environ.get("CUDA_VISIBLE_DEVICES", "").split(",")
               if item.strip()]
    if not visible:
        return str(index)
    if index >= len(visible):
        raise RuntimeError(f"{device} is not in CUDA_VISIBLE_DEVICES={','.join(visible)}.")
    return visible[index]


def _gpu_memory_report(stage: str, device: str) -> None:
    """VRAM use via nvidia-smi, without creating a PyTorch context on that GPU."""
    import subprocess

    if device == "cpu":
        return
    try:
        output = subprocess.run(
            ["nvidia-smi", "--query-gpu=memory.used,memory.total", "--format=csv,noheader,nounits",
             "-i", _physical_gpu(device)],
            capture_output=True, text=True, timeout=10, check=True,
        ).stdout.strip()
        used, total = (float(value) for value in output.split(","))
    except Exception:  # noqa: BLE001 - a missing report must not stop the agent
        logger.debug("nvidia-smi memory query failed", exc_info=True)
        return
    logger.info("VRAM after %s on %s: %.1f GiB used of %.1f GiB", stage, device,
                used / 1024, total / 1024)


class LlamaServer:
    """A llama-server child process that serves one GGUF on one GPU.

    Started early so it loads the weights while the ASR and TTS load. Only the
    selected GPU is visible to it, and every layer must fit there: a partial
    CPU offload would be an order of magnitude slower, so it fails instead.
    """

    PID_FILE = Path(os.getenv("TMPDIR", "/tmp")) / f"asr-agent-llama-server-{getattr(os, 'getuid', int)()}.pid"
    running: set = set()

    def __init__(self, device: str) -> None:
        self.device = device
        self.process = None
        self.url = ""
        self.model_path = ""
        self.log_path = Path(LLAMA_SERVER_LOG).resolve()

    @staticmethod
    def binary() -> str:
        import shutil

        found = shutil.which(LLAMA_SERVER_BIN)
        if found:
            return found
        raise RuntimeError(
            f"llama-server not found at LLAMA_SERVER_BIN={LLAMA_SERVER_BIN!r}. Build it with the "
            "notebook's install cell, or set TRANSLATION_ENGINE=transformers."
        )

    @staticmethod
    def resolve_model() -> str:
        if os.path.isfile(LLAMA_GGUF_FILE):
            return LLAMA_GGUF_FILE
        from huggingface_hub import hf_hub_download

        logger.info("Downloading %s from %s (cached after the first run) ...",
                    LLAMA_GGUF_FILE, LLAMA_GGUF_REPO)
        return hf_hub_download(LLAMA_GGUF_REPO, LLAMA_GGUF_FILE, token=HF_TOKEN)

    def command(self, binary: str, port: int) -> list[str]:
        return [
            binary, "-m", self.model_path, "--host", "127.0.0.1", "--port", str(port),
            "-ngl", "999", "--fit", "off", "-c", str(LLAMA_CTX), "-np", "1",
            "-t", str(LLAMA_THREADS), "-tb", str(LLAMA_THREADS), "--poll", "0",
            "-cram", "0", "--no-webui",
            *(["--spec-type", LLAMA_SPEC_TYPE] if LLAMA_SPEC_TYPE else []),
        ]

    def environment(self) -> dict:
        env = os.environ.copy()
        if self.device == "cpu":
            env["CUDA_VISIBLE_DEVICES"] = ""
        else:
            env["CUDA_VISIBLE_DEVICES"] = _physical_gpu(self.device)
        return env

    def start(self) -> None:
        import atexit
        import socket
        import subprocess

        binary = self.binary()
        self._kill_stale()
        self.model_path = self.resolve_model()
        with socket.socket() as probe:
            probe.bind(("127.0.0.1", 0))
            port = probe.getsockname()[1]
        self.url = f"http://127.0.0.1:{port}"
        logger.info("Starting llama-server on %s with %s ...", self.device, Path(self.model_path).name)
        with self.log_path.open("w", encoding="utf-8") as log:
            self.process = subprocess.Popen(
                self.command(binary, port), env=self.environment(), stdin=subprocess.DEVNULL,
                stdout=log, stderr=subprocess.STDOUT,
            )
        self.PID_FILE.write_text(str(self.process.pid))
        LlamaServer.running.add(self)
        atexit.register(self.stop)

    def _kill_stale(self) -> None:
        """Stops a server left behind by a killed previous run; it would hold the VRAM."""
        import signal

        try:
            pid = int(self.PID_FILE.read_text().strip())
            cmdline = Path(f"/proc/{pid}/cmdline").read_bytes()
        except (OSError, ValueError):
            return
        if b"llama-server" not in cmdline:
            return
        logger.warning("Stopping a llama-server (pid %d) left over from a previous run.", pid)
        with contextlib.suppress(OSError):
            os.kill(pid, signal.SIGKILL)
        deadline = time.monotonic() + 10
        while self._alive(pid) and time.monotonic() < deadline:
            time.sleep(0.1)

    @staticmethod
    def _alive(pid: int) -> bool:
        try:
            state = Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()[0]
        except (OSError, IndexError):
            return False
        return state != "Z"  # a zombie holds no GPU memory any more

    def log_tail(self, lines: int = 25) -> str:
        try:
            return "\n".join(self.log_path.read_text(errors="replace").splitlines()[-lines:])
        except OSError:
            return "(no llama-server log)"

    def wait_ready(self) -> None:
        import urllib.error
        import urllib.request

        deadline = time.monotonic() + LLAMA_STARTUP_SECONDS
        while time.monotonic() < deadline:
            if self.process.poll() is not None:
                raise RuntimeError(
                    f"llama-server exited with code {self.process.returncode} while loading "
                    f"(full log: {self.log_path}). Last lines:\n{self.log_tail()}"
                )
            try:
                with urllib.request.urlopen(self.url + "/health", timeout=5) as response:
                    if response.status == 200:
                        return
            except (urllib.error.URLError, OSError):
                pass
            time.sleep(0.5)
        raise RuntimeError(f"llama-server was not ready after {LLAMA_STARTUP_SECONDS:.0f} s "
                           f"(full log: {self.log_path}). Last lines:\n{self.log_tail()}")

    def stop(self) -> None:
        LlamaServer.running.discard(self)
        process, self.process = self.process, None
        if process is None or process.poll() is not None:
            return
        process.terminate()
        try:
            process.wait(timeout=10)
        except Exception:  # noqa: BLE001 - escalate to a hard kill
            process.kill()
        with contextlib.suppress(OSError):
            if self.PID_FILE.read_text().strip() == str(process.pid):
                self.PID_FILE.unlink()


class LlamaCppTranslator:
    """TRANSLATION_MODEL served by llama.cpp (TRANSLATION_ENGINE=llamacpp).

    The prompt is rendered and tokenized by the official processor, exactly as
    for the transformers engine, and sent as token ids, so llama-server adds no
    second BOS and applies no template of its own. Decoding is greedy.
    """

    def __init__(self, server: LlamaServer) -> None:
        load_kwargs: dict = {}
        if HF_TOKEN:
            load_kwargs["token"] = HF_TOKEN
        load_chat_template(self, load_kwargs)
        self.server = server
        self.quantized = False  # not bitsandbytes 4-bit; the GGUF type is in .dtype
        self.dtype = f"llama.cpp {Path(server.model_path).name}"
        self.last_hit_budget = False
        self.last_timings: dict = {}
        self._lock = threading.Lock()
        server.wait_ready()
        self._check_vocabulary()

    def _post(self, path: str, payload: dict) -> dict:
        import urllib.request

        request = urllib.request.Request(
            self.server.url + path, data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(request, timeout=30) as response:
            return json.loads(response.read().decode("utf-8"))

    def _check_vocabulary(self) -> None:
        """Fails fast if the GGUF does not share the official tokenizer's vocabulary.

        Prompt ids from a different tokenizer would still yield fluent-looking
        but meaningless output, so the server must decode our ids back exactly.
        """
        probe = "صباح الخير. Guten Morgen."
        ids = list(self.tokenizer(probe, add_special_tokens=False)["input_ids"])
        decoded = self._post("/detokenize", {"tokens": ids}).get("content", "")
        if decoded.strip() != probe:
            raise RuntimeError(
                f"The GGUF {Path(self.server.model_path).name} does not match the tokenizer of "
                f"{TRANSLATION_MODEL}: ids {ids[:8]} decode to {decoded[:60]!r}. Use a GGUF of "
                "the same model (LLAMA_GGUF_REPO/LLAMA_GGUF_FILE)."
            )

    def stream(self, text: str, context: list[tuple[str, str]], emit) -> None:
        """Generates the translation and calls `emit(piece)` for each new piece of it."""
        stream_translation(self, text, context, emit)

    def generate(self, text: str, context: list[tuple[str, str]], emit, thinking: bool = False) -> None:
        """One generation; `emit` receives every piece, including any reasoning."""
        import urllib.error
        import urllib.request

        with self._lock:
            prompt = [int(token) for token in chat_inputs(self, text, context, thinking)["input_ids"][0].tolist()]
            source_tokens = len(self.tokenizer(text)["input_ids"])
            budget = translation_budget(source_tokens, thinking)
            payload = {
                "prompt": prompt, "n_predict": budget, "stream": True,
                "temperature": 0.0, "repeat_penalty": 1.05, "cache_prompt": True,
            }
            request = urllib.request.Request(
                self.server.url + "/completion", data=json.dumps(payload).encode("utf-8"),
                headers={"Content-Type": "application/json"},
            )
            final: dict = {}
            try:
                with urllib.request.urlopen(request, timeout=120) as response:
                    for raw in response:
                        line = raw.decode("utf-8").strip()
                        if not line.startswith("data:"):
                            continue
                        data = line[5:].strip()
                        if data == "[DONE]":
                            break
                        event = json.loads(data)
                        if "error" in event:
                            raise RuntimeError(f"llama-server error: {event['error']}")
                        if event.get("content"):
                            emit(event["content"])
                        if event.get("stop"):
                            final = event
                            break
            except urllib.error.HTTPError as exc:
                body = exc.read().decode("utf-8", errors="replace")[:500]
                raise RuntimeError(f"llama-server returned HTTP {exc.code}: {body}") from exc
            except (urllib.error.URLError, ConnectionError) as exc:
                raise RuntimeError(f"llama-server is not reachable ({exc}). Last log lines:\n"
                                   f"{self.server.log_tail()}") from exc
            if not final:
                raise RuntimeError("llama-server ended the stream without a final event. Last log "
                                   f"lines:\n{self.server.log_tail()}")
            self.last_timings = final.get("timings") or {}
            stop_type = final.get("stop_type")
            self.last_hit_budget = (stop_type == "limit" if stop_type
                                    else final.get("tokens_predicted", 0) >= budget)
            if self.last_hit_budget:
                logger.warning(
                    "Translation hit its %d-token budget for a %d-token source - the output is "
                    "cut off. Raise TRANSLATION_TOKEN_RATIO or MAX_GEN_TOKENS.",
                    budget, source_tokens,
                )
            if self.last_timings:
                logger.debug("llama.cpp: prompt %d tok in %.0f ms, %d tok at %.1f tok/s",
                             self.last_timings.get("prompt_n", 0), self.last_timings.get("prompt_ms", 0),
                             self.last_timings.get("predicted_n", 0),
                             self.last_timings.get("predicted_per_second", 0))

    def translate(self, text: str, context: list[tuple[str, str]] = ()) -> str:
        parts: list[str] = []
        self.stream(text, list(context), parts.append)
        return "".join(parts).strip()


# Strong clause boundaries (sentence end, colon, semicolon, newline) and the
# weak ones used only when a chunk would otherwise grow too long.
_STRONG_BREAK = re.compile(r"[.!?؟…:;\n]")
_WEAK_BREAK = re.compile(r"[,،)\u00bb\"]")


def speakable_target(index: int) -> int:
    """Target length of the chunk with this index within a translation.

    The first chunk is deliberately short so audio starts early; later chunks
    grow quickly because every TTS call carries a fixed per-call cost, so
    splitting one sentence into many chunks multiplies the GPU work.
    """
    if index <= 0:
        return TTS_FIRST_CHUNK_CHARS
    return min(TTS_MAX_CHUNK_CHARS, TTS_CHUNK_CHARS * index)


def split_speakable(buffer: str, index: int, flush: bool) -> tuple[str, str]:
    """Splits off the next chunk that is worth speaking.

    Returns (chunk, rest); an empty chunk means "keep buffering". The cut is
    the *earliest* clause boundary, so audio starts as soon as a speakable unit
    exists instead of waiting for the longest one that still fits. The target
    length only decides when to start looking: a complete sentence that falls
    somewhat short of it is still a better chunk than a padded one.

    TTS_MAX_CHUNK_CHARS bounds the result even when flushing - a translation
    without sentence punctuation would otherwise reach the TTS in one piece,
    and a single call then has to synthesise half a minute of audio.
    """
    text = buffer.lstrip()
    if not text:
        return "", ""
    if flush and len(text) <= TTS_MAX_CHUNK_CHARS:
        return text, ""
    target = speakable_target(index)
    if not flush and len(text) < target:
        return "", buffer
    # The TTS needs a few words of context to sound natural, so never cut below
    # this even when a sentence ends very early.
    floor = max(TTS_MIN_CHUNK_CHARS, target // 2)

    window = text[: max(target, TTS_MAX_CHUNK_CHARS)]
    cut = min((m.end() for m in _STRONG_BREAK.finditer(window) if m.end() >= floor), default=0)
    if not cut and len(text) >= TTS_MAX_CHUNK_CHARS:
        cut = min((m.end() for m in _WEAK_BREAK.finditer(window) if m.end() >= floor), default=0)
        if not cut:
            cut = window.rfind(" ")
    if cut <= 0:
        return (text, "") if flush else ("", buffer)
    return text[:cut].strip(), text[cut:]


def final_chunks(buffer: str, index: int) -> list[str]:
    """Bounded chunks for the tail of a translation, in order."""
    chunks: list[str] = []
    while buffer.strip():
        chunk, buffer = split_speakable(buffer, index + len(chunks), flush=True)
        if not chunk:
            break
        chunks.append(chunk)
    return chunks


def is_speakable(text: str) -> bool:
    """Phonon rejects input without a single pronounceable character."""
    return any(character.isalnum() for character in text)


# ---------------------------------------------------------------------------
# TTS
# ---------------------------------------------------------------------------


def _resample(audio: np.ndarray, source_rate: int, target_rate: int) -> np.ndarray:
    if source_rate == target_rate or audio.size == 0:
        return audio
    duration = audio.size / source_rate
    target_len = max(1, int(round(duration * target_rate)))
    source_t = np.linspace(0.0, duration, num=audio.size, endpoint=False, dtype=np.float64)
    target_t = np.linspace(0.0, duration, num=target_len, endpoint=False, dtype=np.float64)
    return np.interp(target_t, source_t, audio).astype(np.float32)


# WSOLA frames: 25 ms of audio spliced within a 5 ms search window. The search
# is what keeps the pitch periods aligned across a splice, which is the whole
# difference between "a faster speaker" and the phasing of plain overlap-add.
_STRETCH_WINDOW = AUDIO_SAMPLE_RATE // 40
_STRETCH_SEARCH = AUDIO_SAMPLE_RATE // 200


def time_stretch(audio: np.ndarray, speed: float) -> np.ndarray:
    """Plays `audio` `speed` times faster without shifting its pitch (WSOLA)."""
    window, search = _STRETCH_WINDOW, _STRETCH_SEARCH
    hop_out = window // 2
    hop_in = int(round(hop_out * speed))
    if speed <= 1.001 or hop_in <= hop_out or audio.size < window + hop_in + search:
        return audio
    taper = np.hanning(window + 2)[1:-1].astype(np.float32)
    frames = int(np.ceil((audio.size - window) / hop_in)) + 1
    out = np.zeros((frames - 1) * hop_out + window, dtype=np.float32)
    weight = np.zeros_like(out)
    reference = None
    for index in range(frames):
        # The read position follows a fixed grid and the search only shifts the
        # current frame. Anchoring the search on the previous *chosen* position
        # instead lets the shifts accumulate, and the tail of the chunk is then
        # never reached - which drops the end of the sentence.
        nominal = index * hop_in
        start = nominal
        if reference is not None and float(reference @ reference) > 1e-9:
            low = max(0, nominal - search)
            high = min(audio.size - window, nominal + search)
            if high > low:
                candidates = np.lib.stride_tricks.sliding_window_view(
                    audio[low:high + window], window)
                start = low + int(np.argmax(candidates @ reference))
        frame = audio[start:start + window]
        at = index * hop_out
        out[at:at + frame.size] += frame * taper[:frame.size]
        weight[at:at + frame.size] += taper[:frame.size]
        # What the next frame has to continue, so the splice stays periodic.
        reference = audio[start + hop_out:start + hop_out + window]
        if reference.size < window:
            reference = None
    return np.divide(out, weight, out=np.zeros_like(out), where=weight > 1e-3)


class XttsSynthesizer:
    """XTTS-v2 voice (only used when TTS_BACKEND=xtts)."""

    def __init__(self) -> None:
        self.model = None
        self.speaker = os.getenv("XTTS_SPEAKER", "").strip() or None
        self.speaker_wav = os.getenv("XTTS_SPEAKER_WAV", "").strip() or None
        self.sample_rate = AUDIO_SAMPLE_RATE

    def load(self):
        if self.model is not None:
            return self.model
        if self.speaker_wav and not Path(self.speaker_wav).is_file():
            raise RuntimeError(f"XTTS speaker file not found: {self.speaker_wav}")
        from TTS.api import TTS

        _, device = pick_device_dtype(TTS_DEVICE)
        self.model = TTS(XTTS_MODEL_NAME, gpu=False, progress_bar=False).to(device)
        if not self.speaker and not self.speaker_wav:
            speakers = self.model.speakers or []
            if not speakers:
                raise RuntimeError("XTTS has no default voice; configure XTTS_SPEAKER_WAV.")
            self.speaker = speakers[0]
        rate = getattr(getattr(self.model, "synthesizer", None), "output_sample_rate", None)
        self.sample_rate = int(rate or AUDIO_SAMPLE_RATE)
        return self.model

    def synthesize(self, text: str) -> np.ndarray:
        model = self.load()
        options = {"text": text, "language": TRANSLATION_TARGET_LANG}
        if self.speaker_wav:
            options["speaker_wav"] = self.speaker_wav
        elif self.speaker:
            options["speaker"] = self.speaker
        audio = np.asarray(model.tts(**options), dtype=np.float32).reshape(-1)
        return _resample(audio, self.sample_rate, AUDIO_SAMPLE_RATE)


class PhononSynthesizer:
    """Gradium Phonon via its `ptts` Python package (TTS_BACKEND=phonon).

    Runs on the CPU in its own Rust runtime, so it neither needs a GPU nor
    competes with the ASR and translator for VRAM.
    """

    def __init__(self) -> None:
        self.tts = None
        self.sample_rate = AUDIO_SAMPLE_RATE

    def load(self):
        if self.tts is not None:
            return self.tts
        import ptts

        if PHONON_THREADS:
            set_threads = getattr(ptts, "set_num_threads", None)
            if set_threads is None:
                logger.warning("This ptts version has no set_num_threads(); PHONON_THREADS is ignored.")
            else:
                # Sizes Phonon's global thread pool, so it must run before the model loads.
                set_threads(PHONON_THREADS)
        logger.info("Loading Phonon %s (lang %s, voice %s) on the CPU (%s threads) ...",
                    PHONON_MODEL, TRANSLATION_TARGET_LANG, PHONON_VOICE or "model default",
                    PHONON_THREADS or "default")
        try:
            self.tts = ptts.TTS(PHONON_MODEL, lang=TRANSLATION_TARGET_LANG)
        except Exception as exc:  # noqa: BLE001 - wrapped with actionable guidance
            raise RuntimeError(
                f"Could not load Phonon ({PHONON_MODEL}): {type(exc).__name__}: {exc}. "
                "The Phonon 40m models are gated: accept the terms on the model's Hugging "
                "Face page with the account whose HF_TOKEN is configured."
            ) from exc
        self.sample_rate = int(self.tts.sample_rate)
        logger.info("Phonon ready (%d Hz); voices: %s", self.sample_rate,
                    ", ".join(map(str, self.tts.voices)) or "none listed")
        return self.tts

    def synthesize(self, text: str) -> np.ndarray:
        tts = self.load()
        pcm = tts.synth(text, voice=PHONON_VOICE) if PHONON_VOICE else tts.synth(text)
        audio = np.asarray(pcm, dtype=np.float32).reshape(-1)
        if audio.size == 0 or not np.isfinite(audio).all():
            raise RuntimeError("Phonon returned empty or non-finite audio for a non-empty text.")
        return _resample(audio, self.sample_rate, AUDIO_SAMPLE_RATE)


class SpeechSynthesizer:
    """Spoken output for the translation; the engine is picked by TTS_BACKEND."""

    _ENGINES = {"phonon": PhononSynthesizer, "xtts": XttsSynthesizer}

    def __init__(self) -> None:
        self.engine = self._ENGINES.get(TTS_BACKEND, PhononSynthesizer)()
        self._lock = threading.Lock()

    def load(self) -> None:
        with self._lock:
            self.engine.load()

    def synthesize(self, text: str) -> np.ndarray:
        with self._lock:
            start = time.perf_counter()
            audio = self.engine.synthesize(text)
            ms = (time.perf_counter() - start) * 1000
        seconds = audio.size / AUDIO_SAMPLE_RATE
        logger.debug("TTS %.0f ms for %.1f s audio (rtf %.2f)", ms, seconds, (ms / 1000) / max(seconds, 1e-6))
        return audio


# ---------------------------------------------------------------------------
# Sentence assembly
# ---------------------------------------------------------------------------

_SENTENCE_END = tuple(".!?؟…۔")
_OPEN_END = tuple("،,:؛;-–—")
_ARABIC_MARKS = re.compile("[\u0610-\u061a\u064b-\u065f\u0670\u06d6-\u06ed\u0640]")
_EDGE_PUNCTUATION = "\"'«»“”„()[]{}" + "".join(_SENTENCE_END + _OPEN_END)


def _normalize_arabic(word: str) -> str:
    word = _ARABIC_MARKS.sub("", word).strip(_EDGE_PUNCTUATION)
    return word.translate(str.maketrans("أإآٱى", "اااای"))


# Words that cannot close an Arabic sentence because they need what follows:
# conjunctions, prepositions, subordinators, relative pronouns, vocatives and
# particles that govern a verb. Normalised (no hamza seat, alif maqsura -> ya).
_OPEN_WORDS = frozenset(_normalize_arabic(word) for word in (
    "و", "ف", "ب", "ل", "ك", "ثم", "أو", "أم", "بل", "لكن", "لكنّ", "حتى",
    "في", "من", "إلى", "على", "عن", "مع", "عند", "بين", "منذ", "نحو", "دون",
    "لدى", "لدن", "تجاه", "خلال", "عبر", "ضد",
    "أن", "إن", "لأن", "كأن", "لكي", "كي", "إذا", "إذ", "لو", "لولا", "لما",
    "حيث", "بينما", "كما", "مثل", "ليت", "لعل", "إلا", "سوى",
    "الذي", "التي", "الذين", "اللذان", "اللتان", "اللاتي", "اللواتي", "اللائي",
    "يا", "أيها", "أيتها", "هل", "أ", "قد", "لن", "لم", "سوف", "ما", "عسى",
))


def incomplete_reason(text: str, forced_cut: bool = False) -> str | None:
    """Why `text` is not yet a translatable sentence, or None if it is.

    A sentence-final mark makes a short text complete, but never overrides a
    forced split: the ASR may punctuate every output, even a cut one.
    """
    if forced_cut:
        return "split at MAX_UTTERANCE_SECONDS"
    stripped = text.strip().rstrip("\"'«»“”)]")
    if not stripped:
        return "empty"
    if stripped.endswith(_SENTENCE_END):
        return None
    if stripped.endswith(_OPEN_END):
        return f"ends with {stripped[-1]!r}"
    words = stripped.split()
    last = _normalize_arabic(words[-1])
    if last in _OPEN_WORDS:
        return f"ends with {words[-1]!r}"
    if len(words) < TRANSLATION_MIN_WORDS:
        return f"only {len(words)} word(s)"
    return None


def merge_turns(first: "Turn", second: "Turn") -> "Turn":
    """Joins a held fragment with its continuation into one turn.

    The merged turn keeps the first fragment's id (its translation line) and
    the second one's capture time, so latency is measured from the real end.
    """
    if first.audio is None or second.audio is None:
        audio = first.audio if second.audio is None else second.audio
    else:
        audio = np.concatenate((first.audio, second.audio))
    return Turn(
        identity=first.identity,
        utterance_id=first.utterance_id,
        audio=audio,
        captured_at=second.captured_at,
        source_text=f"{first.source_text} {second.source_text}".strip(),
        asr_ms=first.asr_ms + second.asr_ms,
        forced_cut=second.forced_cut,
        fragments=first.fragments + second.fragments,
    )


# ---------------------------------------------------------------------------
# Pipeline
# ---------------------------------------------------------------------------


@dataclass
class Turn:
    """One utterance travelling through the pipeline."""

    identity: str
    utterance_id: str
    audio: np.ndarray | None
    captured_at: float
    source_text: str = ""
    translation: str = ""
    wants_audio: bool = False
    forced_cut: bool = False
    fragments: int = 1
    asr_ms: float = 0.0
    translation_ms: float = 0.0
    first_token_ms: float = 0.0
    tts_ms: float = 0.0
    audio_seconds: float = 0.0
    first_audio_at: float | None = None
    chunks: int = 0
    played_speed: float = 1.0


@dataclass
class AudioChunk:
    turn: Turn
    samples: np.ndarray
    last: bool = False
    tail_gap: float = field(default=TURN_GAP_SECONDS)


class TranslationContext:
    """The previous (source, translation) pairs sent with each translation.

    A sliding window changes the prompt right after the system prompt on every
    turn. llama-server cannot reuse such a prompt for hybrid models like
    Qwen3.8 (recurrent layers can only resume from a checkpoint, and it places
    those near the end of the previous prompt), so it would re-process the whole
    prompt each time. With prefix_cache the history instead grows to twice
    `keep` turns and then drops back to the newest `keep`: in between, every
    prompt extends the previous one and only its new tokens are processed.
    """

    def __init__(self, keep: int, prefix_cache: bool) -> None:
        self.keep = keep
        self.limit = keep * 2 if prefix_cache else keep
        self.turns: list[tuple[str, str]] = []

    def append(self, pair: tuple[str, str]) -> None:
        if not self.keep:
            return
        self.turns.append(pair)
        if len(self.turns) > self.limit:
            del self.turns[:-self.keep]

    def __iter__(self):
        return iter(self.turns)

    def __len__(self) -> int:
        return len(self.turns)


class Pipeline:
    """Stage workers for one LiveKit room.

    Every stage owns a task and a queue, so an utterance can be transcribed
    while the previous one is being translated, spoken, and played back. The
    playout stage is deliberately separate: it runs in real time and must never
    be able to stall a GPU stage, which is what made the old single-loop design
    drift further behind with every turn.
    """

    def __init__(self, asr: AsrEngine, translator: Translator, speech: SpeechSynthesizer,
                 room: rtc.Room, audio_source: rtc.AudioSource, scheduler: GpuScheduler,
                 translation_scheduler: GpuScheduler | None = None,
                 tts_scheduler: GpuScheduler | None = None) -> None:
        self.asr = asr
        self.translator = translator
        self.speech = speech
        self.room = room
        self.audio_source = audio_source
        self.gpu = scheduler
        self.translation_gpu = translation_scheduler if translation_scheduler is not None else scheduler
        self.tts_gpu = tts_scheduler if tts_scheduler is not None else scheduler

        self.asr_queue: asyncio.Queue[Turn] = asyncio.Queue()
        self.translation_queue: asyncio.Queue[Turn] = asyncio.Queue()
        self.tts_queue: asyncio.Queue[tuple[Turn, str, bool]] = asyncio.Queue()
        self.playout_queue: asyncio.Queue[AudioChunk] = asyncio.Queue()

        self.speakers: dict[str, SpeakerStream] = {}
        self.audio_enabled: dict[str, bool] = {}
        self.translation_context = TranslationContext(
            TRANSLATION_CONTEXT_TURNS, prefix_cache=TRANSLATION_ENGINE == "llamacpp"
        )
        self._interim_sizes: dict[str, int] = {}
        # Sentence assembly, per speaker: the held fragment, its release timer
        # and how many of the speaker's segments are still waiting for the ASR.
        self._held: dict[str, Turn] = {}
        self._hold_timers: dict[str, asyncio.TimerHandle] = {}
        self._asr_pending: collections.Counter[str] = collections.Counter()
        self._playout_backlog = 0.0
        self._backlog_warned = 0.0
        self._playing_turn: str | None = None
        self._skipped_turns: set[str] = set()
        self._background: set[asyncio.Task] = set()

    def _spawn(self, coro) -> asyncio.Task:
        """Fire-and-forget send that must not hold up a GPU slot."""
        task = asyncio.create_task(coro)
        self._background.add(task)
        task.add_done_callback(self._background.discard)
        return task

    # -- stage 0: VAD callback ---------------------------------------------

    def on_utterance(self, speaker: SpeakerStream, audio: np.ndarray | None, captured_at: float,
                     forced_cut: bool = False) -> None:
        turn = Turn(speaker.identity, speaker.utterance_id, audio, captured_at, forced_cut=forced_cut)
        speaker.next_utterance()
        self._interim_sizes.pop(speaker.identity, None)
        self._asr_pending[speaker.identity] += 1
        self.asr_queue.put_nowait(turn)

    # -- stage 1: ASR -------------------------------------------------------

    async def run_asr(self) -> None:
        while True:
            turn = await self.asr_queue.get()
            try:
                if turn.audio is None:
                    await self._send(turn.identity, "final", turn.utterance_id, "", TRANSCRIPT_TOPIC)
                    continue
                started = time.monotonic()
                try:
                    text = await self.gpu.run(PRIO_TURN, self.asr.transcribe, turn.audio)
                except Exception:
                    logger.exception("Transcription failed")
                    continue
                turn.asr_ms = (time.monotonic() - started) * 1000
                turn.source_text = (text or "").strip()
                await self._send(turn.identity, "final", turn.utterance_id, turn.source_text, TRANSCRIPT_TOPIC)
                if turn.source_text:
                    self._assemble(turn)
            finally:
                if self._asr_pending[turn.identity] > 0:
                    self._asr_pending[turn.identity] -= 1
                self.asr_queue.task_done()

    # -- stage 1a: sentence assembly ----------------------------------------

    def _assemble(self, turn: Turn) -> None:
        """Holds an incomplete fragment until its continuation arrives."""
        held = self._held.pop(turn.identity, None)
        self._cancel_hold(turn.identity)
        if held is not None:
            turn = merge_turns(held, turn)
        if SENTENCE_ASSEMBLY:
            reason = incomplete_reason(turn.source_text, turn.forced_cut)
            speech = turn.audio.size / SAMPLE_RATE if turn.audio is not None else 0.0
            if reason is not None and speech < MAX_SENTENCE_SECONDS:
                logger.debug("Holding %s for its continuation (%s): %r",
                             turn.utterance_id, reason, turn.source_text[-80:])
                self._held[turn.identity] = turn
                self._arm_hold(turn.identity)
                return
            if reason is not None:
                logger.info("Translating %s although it looks unfinished (%s): it already "
                            "holds %.0fs of speech (MAX_SENTENCE_SECONDS)",
                            turn.utterance_id, reason, speech)
        self._queue_translation(turn)

    def _queue_translation(self, turn: Turn) -> None:
        turn.wants_audio = self.audio_enabled.get(turn.identity, False)
        self.translation_queue.put_nowait(turn)

    def _arm_hold(self, identity: str) -> None:
        loop = asyncio.get_running_loop()
        self._hold_timers[identity] = loop.call_later(SENTENCE_HOLD_SECONDS, self._release_held, identity)

    def _cancel_hold(self, identity: str) -> None:
        timer = self._hold_timers.pop(identity, None)
        if timer is not None:
            timer.cancel()

    def _release_held(self, identity: str) -> None:
        """Translates a held fragment once no continuation can be on its way."""
        self._hold_timers.pop(identity, None)
        if identity not in self._held:
            return
        still_talking = any(s.identity == identity and s.speaking for s in self.speakers.values())
        if still_talking or self._asr_pending[identity] > 0:
            self._arm_hold(identity)
            return
        turn = self._held.pop(identity)
        logger.info("No continuation for %s after %.1fs of silence; translating the fragment as is: %r",
                    turn.utterance_id, SENTENCE_HOLD_SECONDS, turn.source_text[-80:])
        self._queue_translation(turn)

    # -- stage 1b: best-effort live captions --------------------------------

    async def run_interim(self) -> None:
        """Live Arabic captions, only ever while the critical path is idle.

        Re-transcribing a growing buffer is quadratic work, so this stage polls
        at a low rate and yields the GPU to anything on the ASR -> translation
        -> TTS path.
        """
        if not INTERIM_CAPTIONS:
            return
        while True:
            speaker = self._next_interim()
            if speaker is None or self._critical_busy():
                await asyncio.sleep(0.15)
                continue
            audio = speaker.snapshot()
            if audio is None or audio.size == 0:
                await asyncio.sleep(0.15)
                continue
            utterance_id = speaker.utterance_id
            self._interim_sizes[speaker.identity] = speaker.pending_chunks
            try:
                text = await self.gpu.run(PRIO_INTERIM, self.asr.transcribe, audio)
            except Exception:
                logger.exception("Interim transcription failed")
                await asyncio.sleep(0.5)
                continue
            # Skip if the utterance was finalised meanwhile; its final follows.
            if text and utterance_id == speaker.utterance_id:
                await self._send(speaker.identity, "interim", utterance_id, text, TRANSCRIPT_TOPIC)

    def _critical_busy(self) -> bool:
        return (
            self.gpu.busy
            or self.translation_gpu.busy
            or self.tts_gpu.busy
            or self.asr_queue.qsize() > 0
            or self.translation_queue.qsize() > 0
            or self.tts_queue.qsize() > 0
        )

    def _next_interim(self) -> SpeakerStream | None:
        candidates = [
            s for s in self.speakers.values()
            if s.speaking
            and s.pending_chunks - self._interim_sizes.get(s.identity, 0) >= INTERIM_STEP_CHUNKS
            and s.pending_speech_chunks >= MIN_SPEECH_CHUNKS
        ]
        return max(
            candidates,
            key=lambda s: s.pending_chunks - self._interim_sizes.get(s.identity, 0),
            default=None,
        )

    # -- stage 2: translation ----------------------------------------------

    async def run_translation(self) -> None:
        while True:
            turn = await self.translation_queue.get()
            try:
                await self._translate(turn)
            except Exception:
                logger.exception("Translation for %s failed", turn.identity)
            finally:
                self.translation_queue.task_done()

    async def _translate(self, turn: Turn) -> None:
        loop = asyncio.get_running_loop()
        pieces: asyncio.Queue[str | None] = asyncio.Queue()
        context = list(self.translation_context) if TRANSLATION_CONTEXT_TURNS else []
        started = time.monotonic()
        failure: list[BaseException] = []

        def emit(piece: str) -> None:
            loop.call_soon_threadsafe(pieces.put_nowait, piece)

        def generate() -> None:
            try:
                self.translator.stream(turn.source_text, context, emit)
            except BaseException as exc:  # noqa: BLE001 - surfaced below
                failure.append(exc)
            finally:
                loop.call_soon_threadsafe(pieces.put_nowait, None)

        async with self.translation_gpu.reserve(PRIO_TURN):
            worker = asyncio.create_task(asyncio.to_thread(generate))
            buffer = ""
            spoken = ""
            chunk_index = 0
            last_published = 0.0
            partial: asyncio.Task | None = None
            try:
                while True:
                    piece = await pieces.get()
                    if piece is None:
                        break
                    if not turn.first_token_ms:
                        turn.first_token_ms = (time.monotonic() - started) * 1000
                    turn.translation += piece
                    buffer += piece
                    # Live translation text: the browser replaces the line by
                    # id. Sent fire-and-forget so the network never holds the
                    # GPU slot this stage is sitting on.
                    now = time.monotonic()
                    if now - last_published > 0.15:
                        last_published = now
                        partial = self._spawn(self._send(
                            turn.identity, "translation", turn.utterance_id,
                            turn.translation.strip(), TRANSLATION_TOPIC,
                        ))
                    if turn.wants_audio and STREAM_TTS:
                        while True:
                            chunk, buffer = split_speakable(buffer, chunk_index, flush=False)
                            if not chunk:
                                break
                            chunk_index += 1
                            spoken += chunk
                            self.tts_queue.put_nowait((turn, chunk, False))
            finally:
                await worker
        if failure:
            raise failure[0]

        turn.translation = apply_glossary(turn.translation.strip())
        turn.translation_ms = (time.monotonic() - started) * 1000
        if partial is not None:
            # The last partial must be on the wire before the final text, or it
            # could overwrite the complete translation in the browser.
            await asyncio.gather(partial, return_exceptions=True)
        await self._send(
            turn.identity, "translation", turn.utterance_id, turn.translation, TRANSLATION_TOPIC
        )
        if turn.translation and TRANSLATION_CONTEXT_TURNS:
            self.translation_context.append((turn.source_text, turn.translation))

        if not turn.wants_audio or not turn.translation:
            self._log_turn(turn)
            return
        rest = buffer.strip() if STREAM_TTS else turn.translation
        tail = final_chunks(rest, chunk_index)
        if tail:
            for position, chunk in enumerate(tail):
                self.tts_queue.put_nowait((turn, chunk, position == len(tail) - 1))
        elif STREAM_TTS and spoken:
            self.tts_queue.put_nowait((turn, "", True))
        else:
            self._log_turn(turn)

    # -- stage 3: TTS -------------------------------------------------------

    async def run_tts(self) -> None:
        while True:
            turn, text, last = await self.tts_queue.get()
            samples = np.zeros(0, dtype=np.float32)
            try:
                text = apply_glossary(text)
                if is_speakable(text):
                    started = time.monotonic()
                    samples = await self.tts_gpu.run(PRIO_SPEECH, self.speech.synthesize, text)
                    turn.tts_ms += (time.monotonic() - started) * 1000
                    turn.chunks += 1
                    turn.audio_seconds += samples.size / AUDIO_SAMPLE_RATE
            except Exception:
                logger.exception("Speech synthesis for %s failed", turn.identity)
                samples = np.zeros(0, dtype=np.float32)
            finally:
                self.tts_queue.task_done()
            # Exactly one chunk per turn carries `last`, and only the playout
            # stage reports the turn, so the timing line is logged once.
            if samples.size or last:
                self._enqueue_playout(AudioChunk(turn, samples, last))

    # -- stage 4: playout ---------------------------------------------------

    def _enqueue_playout(self, chunk: AudioChunk) -> None:
        turn_id = chunk.turn.utterance_id
        if turn_id in self._skipped_turns:
            # The turn was skipped while its remaining chunks were still being
            # synthesised; playing them now would speak half a sentence.
            if chunk.last:
                self._skipped_turns.discard(turn_id)
                self._log_turn(chunk.turn)
            return
        self._playout_backlog += chunk.samples.size / AUDIO_SAMPLE_RATE
        self.playout_queue.put_nowait(chunk)
        if MAX_AUDIO_BACKLOG_SECONDS > 0 and self._playout_backlog > MAX_AUDIO_BACKLOG_SECONDS:
            self._drop_backlog()

    def _drop_backlog(self) -> None:
        """Drops whole queued turns so the agent can catch up.

        The last resort: the faster playout above already absorbs a moderate
        backlog without losing a word, so this only runs when synthesis is
        persistently slower than the incoming speech even at MAX_PLAYOUT_SPEED.
        Dropping happens per turn, never per chunk: losing one complete
        sentence is recoverable, a sentence cut in half mid-word is not. The
        turn currently being spoken and the newest turn are always kept.
        """
        target = MAX_AUDIO_BACKLOG_SECONDS / 2
        pending: list[AudioChunk] = []
        while not self.playout_queue.empty():
            pending.append(self.playout_queue.get_nowait())
            self.playout_queue.task_done()

        groups: list[tuple[Turn, list[AudioChunk]]] = []
        for chunk in pending:
            if groups and groups[-1][0] is chunk.turn:
                groups[-1][1].append(chunk)
            else:
                groups.append((chunk.turn, [chunk]))

        dropped_seconds = 0.0
        dropped_turns: list[str] = []
        kept: list[AudioChunk] = []
        for index, (turn, chunks) in enumerate(groups):
            droppable = (
                index < len(groups) - 1
                and turn.utterance_id != self._playing_turn
                and self._playout_backlog - dropped_seconds > target
            )
            if droppable:
                dropped_seconds += sum(c.samples.size for c in chunks) / AUDIO_SAMPLE_RATE
                dropped_turns.append(turn.utterance_id)
                if not any(c.last for c in chunks):
                    self._skipped_turns.add(turn.utterance_id)
                continue
            kept.extend(chunks)
        for chunk in kept:
            self.playout_queue.put_nowait(chunk)

        if dropped_turns:
            logger.warning(
                "Speech output was %.1f s behind even at %.2fx playout; skipped %d whole turn(s) "
                "(%.1f s): %s. Synthesis is slower than real time; shorten "
                "MAX_UTTERANCE_SECONDS or raise MAX_PLAYOUT_SPEED if this repeats.",
                self._playout_backlog, MAX_PLAYOUT_SPEED, len(dropped_turns), dropped_seconds,
                ", ".join(dropped_turns),
            )
            self._playout_backlog -= dropped_seconds
        elif self._playout_backlog > MAX_AUDIO_BACKLOG_SECONDS > 0:
            # Every enqueue re-checks the backlog, so warn only once per level.
            if self._playout_backlog > self._backlog_warned + 2.0:
                self._backlog_warned = self._playout_backlog
                logger.warning(
                    "Speech output is %.1f s behind but nothing can be skipped without cutting a "
                    "sentence in half; the lag will persist until the speaker pauses.",
                    self._playout_backlog,
                )

    def _playout_speed(self) -> float:
        """Playback tempo for the next chunk, derived from the current backlog.

        1.0 while the agent keeps up, ramping to MAX_PLAYOUT_SPEED exactly
        where chunks would otherwise have to be dropped, so content is only
        ever lost after speaking faster has failed to close the gap.
        """
        if MAX_PLAYOUT_SPEED <= 1.0 or self._playout_backlog <= SPEEDUP_BACKLOG_SECONDS:
            return 1.0
        full_speed_at = MAX_AUDIO_BACKLOG_SECONDS or FULL_SPEEDUP_BACKLOG_SECONDS
        span = max(full_speed_at - SPEEDUP_BACKLOG_SECONDS, 1e-6)
        share = min(1.0, (self._playout_backlog - SPEEDUP_BACKLOG_SECONDS) / span)
        return 1.0 + share * (MAX_PLAYOUT_SPEED - 1.0)

    async def run_playout(self) -> None:
        """Pushes synthesised audio to LiveKit in real time.

        capture_frame() blocks at the speed of playback, which is exactly why
        this must be its own task and must not hold a GPU slot.
        """
        while True:
            chunk = await self.playout_queue.get()
            try:
                self._playing_turn = chunk.turn.utterance_id
                speed = self._playout_speed()
                if chunk.samples.size:
                    if chunk.turn.first_audio_at is None:
                        chunk.turn.first_audio_at = time.monotonic()
                    samples = chunk.samples
                    if speed > 1.0:
                        try:
                            samples = await asyncio.to_thread(time_stretch, chunk.samples, speed)
                            chunk.turn.played_speed = max(chunk.turn.played_speed, speed)
                        except Exception:
                            # Normal speed beats losing the whole chunk.
                            logger.exception("Time-stretching failed; playing at normal speed")
                            speed = 1.0
                    try:
                        await self._stream_samples(samples)
                    finally:
                        # Also on failure, or the leaked backlog would speed up
                        # every later chunk for good.
                        self._playout_backlog = max(
                            0.0, self._playout_backlog - chunk.samples.size / AUDIO_SAMPLE_RATE
                        )
                    if self._playout_backlog <= SPEEDUP_BACKLOG_SECONDS:
                        self._backlog_warned = 0.0
                if chunk.last:
                    if chunk.tail_gap > 0:
                        await self._stream_samples(
                            np.zeros(int(chunk.tail_gap / speed * AUDIO_SAMPLE_RATE), dtype=np.float32)
                        )
                    self._playing_turn = None
                    self._log_turn(chunk.turn)
            except Exception:
                logger.exception("Audio playout failed")
                if chunk.last:
                    self._playing_turn = None
            finally:
                self.playout_queue.task_done()

    async def _stream_samples(self, waveform: np.ndarray) -> None:
        samples = (np.clip(np.nan_to_num(waveform), -1.0, 1.0) * 32767).astype(np.int16)
        for offset in range(0, samples.size, AUDIO_FRAME_SAMPLES):
            frame_samples = np.ascontiguousarray(samples[offset:offset + AUDIO_FRAME_SAMPLES])
            if frame_samples.size == 0:
                continue
            frame = rtc.AudioFrame(
                data=frame_samples.tobytes(),
                sample_rate=AUDIO_SAMPLE_RATE,
                num_channels=1,
                samples_per_channel=frame_samples.size,
            )
            await self.audio_source.capture_frame(frame)

    # -- reporting ----------------------------------------------------------

    def _log_turn(self, turn: Turn) -> None:
        speech = (turn.audio.size / SAMPLE_RATE) if turn.audio is not None else 0.0
        parts = [
            f"turn {turn.utterance_id}",
            f"speech {speech:.1f}s",
        ]
        if turn.fragments > 1:
            parts.append(f"{turn.fragments} fragments merged")
        parts += [
            f"asr {turn.asr_ms:.0f}ms",
            f"mt {turn.translation_ms:.0f}ms (first token {turn.first_token_ms:.0f}ms)",
        ]
        if turn.chunks:
            rtf = (turn.tts_ms / 1000) / max(turn.audio_seconds, 1e-6)
            expansion = turn.audio_seconds / speech if speech else 0.0
            parts.append(
                f"tts {turn.tts_ms:.0f}ms in {turn.chunks} chunk(s) "
                f"-> {turn.audio_seconds:.1f}s audio (rtf {rtf:.2f}, {expansion:.2f}x speech)"
            )
        if turn.first_audio_at is not None:
            parts.append(f"first audio {turn.first_audio_at - turn.captured_at:.2f}s after speech end")
        else:
            parts.append(f"text ready {time.monotonic() - turn.captured_at:.2f}s after speech end")
        if turn.played_speed > 1.02:
            parts.append(f"played {turn.played_speed:.2f}x to catch up")
        parts.append(f"backlog {self._playout_backlog:.1f}s")
        logger.info(" | ".join(parts))
        if speech and turn.audio_seconds > OUTPUT_EXPANSION_WARNING * speech:
            # Compute speed cannot fix this: more German audio than Arabic
            # speech means the agent loses ground on every continuous minute.
            logger.warning(
                "Turn %s produced %.1fs of German for %.1fs of Arabic (%.1fx). Sustained above "
                "1.0x no GPU is fast enough to keep up. Source %r -> translation %r",
                turn.utterance_id, turn.audio_seconds, speech, turn.audio_seconds / speech,
                turn.source_text[:200], turn.translation[:400],
            )

    # -- LiveKit plumbing ---------------------------------------------------

    async def _send(self, identity: str, kind: str, utterance_id: str, text: str, topic: str) -> None:
        try:
            await self.room.local_participant.publish_data(
                json.dumps({"type": kind, "id": utterance_id, "text": text}, ensure_ascii=False),
                reliable=True,
                destination_identities=[identity],
                topic=topic,
            )
        except Exception as exc:  # noqa: BLE001 - a dropped caption must not kill the stage
            logger.warning("Sending to %s failed: %s", identity, exc)

    def on_data(self, packet: rtc.DataPacket) -> None:
        if packet.topic != SETTINGS_TOPIC or packet.participant is None:
            return
        try:
            message = json.loads(packet.data.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError):
            return
        if message.get("type") != "settings":
            return
        enabled = message.get("audio_output")
        if isinstance(enabled, bool):
            self.audio_enabled[packet.participant.identity] = enabled

    async def listen(self, track: rtc.Track, identity: str) -> None:
        loop = asyncio.get_running_loop()
        speaker = SpeakerStream(identity, loop, self.on_utterance)
        self.speakers[track.sid] = speaker
        self._interim_sizes.pop(identity, None)
        stream = rtc.AudioStream(track, sample_rate=SAMPLE_RATE, num_channels=1)
        logger.info("Transcribing %s", identity)
        try:
            async for event in stream:
                # The event loop only converts and forwards; the VAD itself runs
                # on the speaker's own thread.
                pcm = np.frombuffer(event.frame.data, dtype=np.int16).astype(np.float32) / 32768.0
                speaker.push(pcm)
        finally:
            self.speakers.pop(track.sid, None)
            self._interim_sizes.pop(identity, None)
            # Non-blocking: the VAD thread flushes its tail utterance and exits
            # on its own, so this stays safe inside a cancelled task.
            speaker.close()
            with contextlib.suppress(Exception):
                await stream.aclose()
            logger.info("%s finished", identity)

    def workers(self) -> list:
        return [
            asyncio.create_task(self.run_asr(), name="asr"),
            asyncio.create_task(self.run_interim(), name="interim"),
            asyncio.create_task(self.run_translation(), name="translate"),
            asyncio.create_task(self.run_tts(), name="tts"),
            asyncio.create_task(self.run_playout(), name="playout"),
        ]


# ---------------------------------------------------------------------------
# Startup
# ---------------------------------------------------------------------------


def prepare_models() -> tuple[AsrEngine, Translator, SpeechSynthesizer]:
    dtype, device = pick_device_dtype(ASR_DEVICE)
    default_translation_dtype, translation_device = pick_device_dtype(TRANSLATION_DEVICE)
    _, tts_device = pick_device_dtype(TTS_DEVICE)
    logger.info("Placement: ASR=%s | translation=%s (%s) | TTS=%s",
                device, translation_device, TRANSLATION_ENGINE, tts_device)
    if TORCH_CPU_THREADS:
        torch.set_num_threads(TORCH_CPU_THREADS)
    if TRANSLATION_BACKEND == "translategemma":
        logger.info(
            "TranslateGemma uses its official %s->%s template; the Qwen system prompt is not "
            "used, and the rolling context travels as earlier user/assistant turns (%d).",
            TRANSLATION_SOURCE_LANG, TRANSLATION_TARGET_LANG, TRANSLATION_CONTEXT_TURNS,
        )
    server = None
    if TRANSLATION_ENGINE == "llamacpp":
        # Loads the GGUF in its own process while the ASR and TTS load below.
        server = LlamaServer(translation_device)
        server.start()
    rng = np.random.default_rng(0)
    warmup_audio = (rng.standard_normal(SAMPLE_RATE) * 0.01).astype(np.float32)

    logger.info("Loading Cohere ASR %s%s", COHERE_MODEL_NAME, " (4-bit)" if COHERE_4BIT else f" ({dtype})")
    asr = AsrEngine(dtype, device)
    asr.transcribe(warmup_audio)
    _vram_report("ASR", device)

    load_silero_vad()  # Cache the VAD weights before the first speaker thread starts.

    # Load the TTS before the translator: if it uses the GPU (XTTS), the
    # translator's 4-bit OOM fallback then accounts for it.
    speech = SpeechSynthesizer()
    logger.info("Preloading %s so the first spoken turn is fast ...", TTS_BACKEND)
    speech.load()
    audio = speech.synthesize("Guten Morgen.")
    if audio.size == 0 or not np.isfinite(audio).all():
        raise RuntimeError("TTS warm-up produced empty or non-finite audio; startup aborted.")
    _vram_report("TTS", tts_device)

    if server is not None:
        logger.info("Waiting for llama-server (%s) ...", Path(server.model_path).name)
        translator = LlamaCppTranslator(server)
    else:
        compute_dtype = translation_dtype(default_translation_dtype, translation_device)
        logger.info("Loading translator %s (%s, %s compute)", TRANSLATION_MODEL,
                    "4-bit" if TRANSLATION_4BIT else "full precision", compute_dtype)
        translator = Translator(compute_dtype, translation_device)
    if not translator.translate("صباح الخير.").strip():
        if getattr(translator, "last_hit_budget", False):
            raise RuntimeError(
                "Translator warm-up generated tokens up to its budget, but all were special "
                f"tokens (computed in {getattr(translator, 'dtype', '?')}). This is the typical "
                "sign of NaN logits from numeric overflow; set TRANSLATION_DTYPE=float32."
            )
        raise RuntimeError("Translator warm-up produced an empty translation; startup aborted.")
    logger.info("Translator ready: %s, %s", "4-bit" if translator.quantized else "not 4-bit",
                getattr(translator, "dtype", "?"))
    if server is not None:
        _gpu_memory_report("translator", translation_device)
    else:
        _vram_report("translator", translation_device)

    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return asr, translator, speech


def ws_url(url: str) -> str:
    if url.startswith("https://"):
        return "wss://" + url[len("https://"):]
    if url.startswith("http://"):
        return "ws://" + url[len("http://"):]
    return url


def bot_token(key: str, secret: str) -> str:
    return (
        api.AccessToken(key, secret)
        .with_identity(BOT_IDENTITY)
        .with_name("Arabic ASR Bot")
        .with_grants(
            api.VideoGrants(
                room_join=True,
                room=ROOM_NAME,
                can_publish=True,
                can_subscribe=True,
                can_publish_data=True,
            )
        )
        .to_jwt()
    )


async def check_credentials(url: str, key: str, secret: str) -> None:
    lkapi = api.LiveKitAPI(url=url, api_key=key, api_secret=secret)
    try:
        await lkapi.room.list_rooms(api.ListRoomsRequest())
    finally:
        await lkapi.aclose()


async def run_room(asr: AsrEngine, translator: Translator, speech: SpeechSynthesizer,
                   url: str, key: str, secret: str) -> None:
    room = rtc.Room()
    audio_source = rtc.AudioSource(
        sample_rate=AUDIO_SAMPLE_RATE, num_channels=1, queue_size_ms=AUDIO_QUEUE_MS
    )
    scheduler, translation_scheduler, tts_scheduler = stage_schedulers()
    pipeline = Pipeline(asr, translator, speech, room, audio_source, scheduler,
                        translation_scheduler, tts_scheduler)
    stage_workers = pipeline.workers()
    listeners: dict[str, asyncio.Task] = {}
    disconnected = asyncio.Event()

    def start_listening(track: rtc.Track, participant: rtc.RemoteParticipant) -> None:
        if track.kind != rtc.TrackKind.KIND_AUDIO or track.sid in listeners:
            return
        task = asyncio.create_task(pipeline.listen(track, participant.identity))
        listeners[track.sid] = task
        task.add_done_callback(lambda _: listeners.pop(track.sid, None))

    def stop_listening(track: rtc.Track) -> None:
        task = listeners.get(track.sid)
        if task:
            task.cancel()

    room.on("track_subscribed", lambda track, _pub, participant: start_listening(track, participant))
    room.on("track_unsubscribed", lambda track, _pub, _participant: stop_listening(track))
    room.on("data_received", pipeline.on_data)
    room.on("disconnected", lambda *_: disconnected.set())

    try:
        await room.connect(ws_url(url), bot_token(key, secret))
        audio_track = rtc.LocalAudioTrack.create_audio_track("german-translation", audio_source)
        await room.local_participant.publish_track(audio_track)
        logger.info(
            "READY: Bot is in room '%s' (streaming pipeline, %d slot(s) per device). "
            "Now open the web app and start the microphone.",
            ROOM_NAME,
            GPU_CONCURRENCY,
        )
        for participant in room.remote_participants.values():
            for publication in participant.track_publications.values():
                if publication.track is not None:
                    start_listening(publication.track, participant)
        await disconnected.wait()
    finally:
        tasks = [*listeners.values(), *stage_workers, *pipeline._background]
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
        await room.disconnect()
        await audio_source.aclose()


async def main() -> None:
    # asyncio.to_thread shares one executor; Colab's 2 vCPUs would otherwise
    # cap it at six threads for ASR, translation, TTS and the VAD handoff.
    asyncio.get_running_loop().set_default_executor(
        ThreadPoolExecutor(max_workers=8, thread_name_prefix="model", initializer=pin_cuda_device)
    )
    pin_cuda_device()
    url = os.environ.get("LIVEKIT_URL", "").strip()
    key = os.environ.get("LIVEKIT_API_KEY", "").strip()
    secret = os.environ.get("LIVEKIT_API_SECRET", "").strip()
    missing = [n for n, v in (("LIVEKIT_URL", url), ("LIVEKIT_API_KEY", key), ("LIVEKIT_API_SECRET", secret)) if not v]
    if missing:
        raise SystemExit(f"Missing in .env: {', '.join(missing)}")

    logger.info("Checking LiveKit credentials ...")
    try:
        await check_credentials(url, key, secret)
    except Exception as exc:
        raise SystemExit(f"LiveKit rejected the credentials or is not reachable: {exc}")
    logger.info("LiveKit credentials are valid.")
    if torch.cuda.is_available():
        for index in range(torch.cuda.device_count()):
            props = torch.cuda.get_device_properties(index)
            logger.info("GPU %d: %s (%.1f GiB)", index, props.name, props.total_memory / 2**30)
    logger.info("ASR model: %s", COHERE_MODEL_NAME)
    logger.info("Translation model: %s (%s)", TRANSLATION_MODEL,
                f"llama.cpp, {LLAMA_GGUF_FILE}" if TRANSLATION_ENGINE == "llamacpp"
                else "4-bit" if TRANSLATION_4BIT else "fp16/bf16")
    if TTS_BACKEND == "phonon":
        logger.info("TTS backend: phonon (%s, voice: %s, CPU; CC BY-NC 4.0 for 40m models)",
                    PHONON_MODEL, PHONON_VOICE or "model default")
    else:
        logger.info("TTS backend: xtts")
    logger.info(
        "Pipeline: %d GPU slot(s), streaming TTS %s, live captions %s",
        GPU_CONCURRENCY,
        "on" if STREAM_TTS else "off",
        "on" if INTERIM_CAPTIONS else "off",
    )
    logger.info("Catch-up: playout up to %.2fx from %.1f s backlog, %s",
                MAX_PLAYOUT_SPEED, SPEEDUP_BACKLOG_SECONDS,
                f"turns dropped only beyond {MAX_AUDIO_BACKLOG_SECONDS:.1f} s"
                if MAX_AUDIO_BACKLOG_SECONDS > 0 else "turns are never dropped")
    if TRANSLATION_ENGINE == "llamacpp" and TRANSLATION_CONTEXT_TURNS:
        logger.info("Translation context: %d-%d previous turns (prefix-cache friendly)",
                    TRANSLATION_CONTEXT_TURNS, TRANSLATION_CONTEXT_TURNS * 2)
    else:
        logger.info("Translation context: %d previous turn(s)", TRANSLATION_CONTEXT_TURNS)
    if TRANSLATION_THINKING != "off":
        logger.info("Translation thinking: %s, up to %d reasoning tokens (never shown or spoken)",
                    TRANSLATION_THINKING, TRANSLATION_THINKING_TOKENS)
    logger.info("Translation profile: %d seed example(s), %d glossary term(s)%s",
                len(SEED_CONTEXT), len(GLOSSARY),
                "" if SEED_CONTEXT or TRANSLATION_BACKEND != "translategemma" else
                " - WARNING: TranslateGemma ignores the system prompt, so without seed "
                "examples it translates with its own generic instruction only")
    logger.info("Max utterance length: %.2f s", MAX_UTTERANCE_SECONDS)
    logger.info("End-of-speech silence: %.2f s", END_SILENCE_SECONDS)
    logger.info("Max generated tokens per pass: %d", MAX_GEN_TOKENS)
    if not HF_TOKEN:
        logger.warning("Cohere ASR is enabled but HF_TOKEN is missing - the repo is gated, so loading will fail.")

    asr, translator, speech = await asyncio.to_thread(prepare_models)
    while True:
        try:
            await run_room(asr, translator, speech, url, key, secret)
            logger.warning("Connection ended, retrying in 5 seconds")
        except Exception:
            logger.exception("Connection error, retrying in 5 seconds")
        await asyncio.sleep(5)


if __name__ == "__main__":
    def stop_on_sigterm(signum, _frame) -> None:
        # The notebook stops the agent with SIGTERM: stop llama-server first so
        # its VRAM is freed even if a model call delays the interpreter exit.
        for server in list(LlamaServer.running):
            server.stop()
        raise SystemExit(128 + signum)

    import signal

    signal.signal(signal.SIGTERM, stop_on_sigterm)
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        pass
