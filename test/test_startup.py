"""Startup regressions; no GPU or model downloads required."""
from types import SimpleNamespace

import numpy as np
import pytest


def fake_startup(bot, monkeypatch, *, translation_error=None, speech_error=None, audio=None):
    calls = []

    def translate(text):
        calls.append("translate")
        if translation_error:
            raise translation_error
        return "Guten Morgen."

    def synthesize(text):
        calls.append("synthesize")
        if speech_error:
            raise speech_error
        return np.ones(2400, dtype=np.float32) if audio is None else audio

    monkeypatch.setattr(bot, "AsrEngine", lambda *args: SimpleNamespace(
        transcribe=lambda audio: calls.append("asr")))
    monkeypatch.setattr(bot, "Translator", lambda *args: (
        calls.append("load-translator") or SimpleNamespace(translate=translate, quantized=False)))
    monkeypatch.setattr(bot, "SpeechSynthesizer", lambda: SimpleNamespace(
        load=lambda: calls.append("load-speech"), synthesize=synthesize))
    monkeypatch.setattr(bot, "load_silero_vad", lambda: None)
    return calls


def test_speech_reserves_memory_before_translator_fallback(bot, monkeypatch):
    calls = fake_startup(bot, monkeypatch)
    bot.prepare_models()
    assert calls.index("synthesize") < calls.index("load-translator")


@pytest.mark.parametrize("stage", ["translation", "speech"])
def test_failed_warmup_prevents_readiness(bot, monkeypatch, stage):
    error = RuntimeError(f"{stage} warmup failed")
    fake_startup(bot, monkeypatch, **{f"{stage}_error": error})
    with pytest.raises(RuntimeError, match=f"{stage} warmup failed"):
        bot.prepare_models()


@pytest.mark.parametrize("audio", [np.zeros(0), np.array([np.nan]), np.array([np.inf])])
def test_invalid_warmup_audio_prevents_readiness(bot, monkeypatch, audio):
    fake_startup(bot, monkeypatch, audio=audio)
    with pytest.raises(RuntimeError, match="audio"):
        bot.prepare_models()


def test_empty_translation_prevents_readiness(bot, monkeypatch):
    fake_startup(bot, monkeypatch)
    monkeypatch.setattr(bot, "Translator", lambda *args: SimpleNamespace(
        translate=lambda text: " ", quantized=False))
    with pytest.raises(RuntimeError, match="empty translation"):
        bot.prepare_models()


def test_a_pasted_hf_token_reaches_every_library_without_whitespace(bot, monkeypatch):
    """Phonon reads HF_TOKEN itself; a trailing newline made its download fail."""
    monkeypatch.setenv("HF_TOKEN", "  hf_example\n")
    assert bot._clean_hf_token() == "hf_example"
    assert bot.os.environ["HF_TOKEN"] == "hf_example"
