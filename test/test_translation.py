"""Translator configuration, device placement and terminology."""
from __future__ import annotations

import asyncio
import re
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent


def dual_gpu(bot, monkeypatch):
    monkeypatch.setattr(bot.torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(bot.torch.cuda, "device_count", lambda: 2)
    monkeypatch.setattr(bot.torch.cuda, "get_device_properties", lambda index: SimpleNamespace(
        name=f"GPU-{index}", total_memory=48 * 2**30))
    monkeypatch.setattr(bot, "ASR_DEVICE", "cuda:0")
    monkeypatch.setattr(bot, "TRANSLATION_DEVICE", "cuda:0")
    monkeypatch.setattr(bot, "TTS_DEVICE", "cuda:1")
    monkeypatch.setattr(bot, "GPU_CONCURRENCY", 1)


def test_tts_defaults_to_its_own_cpu_scheduler():
    """Without TTS_DEVICE, Phonon must not queue behind the GPU slot."""
    code = (
        "import os, sys; sys.path.insert(0, %r); import stubs; stubs.install(); "
        "os.environ.pop('TTS_DEVICE', None); sys.path.insert(0, %r); import bot; print(bot.TTS_DEVICE)"
    ) % (str(ROOT / "test"), str(ROOT))
    result = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    assert result.stdout.split()[-1] == "cpu"


def test_explicit_device_placement_and_dtype(bot, monkeypatch):
    dual_gpu(bot, monkeypatch)
    monkeypatch.setattr(bot.torch.cuda, "get_device_capability",
                        lambda index: (7, 5) if index == 0 else (8, 0))
    assert bot.pick_device_dtype("cuda:0") == (bot.torch.float16, "cuda:0")
    assert bot.pick_device_dtype("cuda:1") == (bot.torch.bfloat16, "cuda:1")
    assert bot._device_map("cuda:1") == {"": 1}
    assert bot._device_map("cpu") == {"": "cpu"}
    with pytest.raises(RuntimeError, match="does not expose"):
        bot.pick_device_dtype("cuda:2")
    with pytest.raises(ValueError, match="Invalid device"):
        bot.pick_device_dtype("gpu1")


def test_device_schedulers_allow_tts_during_translation(bot, monkeypatch):
    dual_gpu(bot, monkeypatch)

    async def scenario():
        asr, translation, speech = bot.stage_schedulers()
        assert asr is translation
        assert speech is not translation
        async with translation.reserve(bot.PRIO_TURN):
            async with speech.reserve(bot.PRIO_SPEECH):
                assert translation.busy and speech.busy
            waiter = asyncio.create_task(asr._acquire(bot.PRIO_TURN))
            await asyncio.sleep(0)
            assert not waiter.done(), "ASR and translation must serialize on GPU 0"
        await waiter
        asr._release()

    asyncio.run(scenario())


def test_single_device_keeps_shared_scheduler(bot, monkeypatch):
    for key in ("ASR_DEVICE", "TRANSLATION_DEVICE", "TTS_DEVICE"):
        monkeypatch.setattr(bot, key, "cpu")
    asr, translation, speech = bot.stage_schedulers()
    assert asr is translation is speech


def test_vram_report_uses_selected_gpu(bot, monkeypatch, caplog):
    dual_gpu(bot, monkeypatch)
    calls = []
    monkeypatch.setattr(bot.torch.cuda, "mem_get_info", lambda index: (
        calls.append(index) or (2 * 2**30, 48 * 2**30)))
    with caplog.at_level("INFO", logger="asr-bot"):
        bot._vram_report("TTS", "cuda:1")
    assert calls == [1]
    assert "cuda:1" in caplog.text


def test_pipeline_uses_separate_tts_admission(bot):
    from test_pipeline import FakeAsr, FakeRoom, FakeSpeech, FakeTranslator, RealtimeAudioSource

    async def scenario():
        speech = FakeSpeech(seconds=0.01)
        scheduler = bot.GpuScheduler(1)
        tts_scheduler = bot.GpuScheduler(1)
        pipeline = bot.Pipeline(FakeAsr(), FakeTranslator(), speech, FakeRoom(),
                                RealtimeAudioSource(), scheduler, scheduler, tts_scheduler)
        turn = bot.Turn("speaker", "test-turn", None, 0)
        pipeline.tts_queue.put_nowait((turn, "Guten Morgen.", True))
        async with scheduler.reserve(bot.PRIO_TURN):
            worker = asyncio.create_task(pipeline.run_tts())
            try:
                await asyncio.wait_for(pipeline.tts_queue.join(), timeout=1)
                assert speech.texts == ["Guten Morgen."]
            finally:
                worker.cancel()
                await asyncio.gather(worker, return_exceptions=True)

    asyncio.run(scenario())


@pytest.mark.parametrize("setting, default, expected", [
    ("auto", "float16", "float16"),
    ("auto", "bfloat16", "bfloat16"),
    ("float32", "float16", "float32"),  # an explicit setting wins
])
def test_translation_dtype(bot, monkeypatch, setting, default, expected):
    monkeypatch.setattr(bot, "TRANSLATION_DTYPE", setting)
    assert bot.translation_dtype(getattr(bot.torch, default), "cuda:0") == getattr(bot.torch, expected)


def test_translation_dtype_rejects_unknown_setting(bot, monkeypatch):
    monkeypatch.setattr(bot, "TRANSLATION_DTYPE", "fp8")
    with pytest.raises(ValueError, match="TRANSLATION_DTYPE"):
        bot.translation_dtype(bot.torch.float16, "cuda:0")


def test_special_token_only_warmup_names_numeric_overflow(bot, monkeypatch):
    """transformers engine: tokens generated up to the budget, all special, empty text."""
    monkeypatch.setattr(bot, "AsrEngine", lambda *args: SimpleNamespace(transcribe=lambda audio: ""))
    monkeypatch.setattr(bot, "SpeechSynthesizer", lambda: SimpleNamespace(
        load=lambda: None, synthesize=lambda text: np.ones(2400, dtype=np.float32)))
    monkeypatch.setattr(bot, "load_silero_vad", lambda: None)
    monkeypatch.setattr(bot, "Translator", lambda dtype, device: SimpleNamespace(
        translate=lambda text: "", quantized=True, dtype=dtype, last_hit_budget=True))
    with pytest.raises(RuntimeError, match="NaN logits.*TRANSLATION_DTYPE=float32"):
        bot.prepare_models()


def test_template_gets_system_prompt_seeds_and_interleaved_context(bot, monkeypatch):
    calls = {}

    class Inputs(dict):
        def to(self, device):
            return self

    class Tokenizer:
        def apply_chat_template(self, messages, **kwargs):
            calls["messages"] = messages
            calls["kwargs"] = kwargs
            return Inputs()

    monkeypatch.setattr(bot, "SEED_CONTEXT", [("seed source", "seed target")])
    engine = bot.Translator.__new__(bot.Translator)
    engine.backend = "qwen"
    engine.tokenizer = Tokenizer()
    engine.model = SimpleNamespace(device="cpu")
    engine._build_inputs("new source", [("old source", "old target")])
    assert calls["messages"] == [
        {"role": "system", "content": bot.TRANSLATION_SYSTEM_PROMPT},
        {"role": "user", "content": "seed source"},
        {"role": "assistant", "content": "seed target"},
        {"role": "user", "content": "old source"},
        {"role": "assistant", "content": "old target"},
        {"role": "user", "content": "new source"},
    ]
    assert calls["kwargs"]["enable_thinking"] is False


def test_system_prompt_names_the_target_language(bot):
    assert "Reply with German translation only" in bot.TRANSLATION_SYSTEM_PROMPT


@pytest.mark.parametrize("text, expected", [
    ("Lob sei Gott, dem Herrn der Welten.", "Lob sei Allah, dem Herrn der Welten."),
    ("Das Haus Gottes", "Das Haus Allahs"),
    # Whole words only: a compound keeps its own meaning.
    ("Der Gottesdienst beginnt.", "Der Gottesdienst beginnt."),
    ("gottesfürchtig", "gottesfürchtig"),
])
def test_glossary_rewrites_whole_words_only(bot, monkeypatch, text, expected):
    monkeypatch.setattr(bot, "GLOSSARY", {"Gott": "Allah", "Gottes": "Allahs"})
    monkeypatch.setattr(bot, "_GLOSSARY_RE", re.compile(r"\b(Gottes|Gott)\b"))
    assert bot.apply_glossary(text) == expected


def test_glossary_configuration_is_validated(bot):
    assert bot._parse_glossary("Gott=Allah, Koran=Qur'an") == {"Gott": "Allah", "Koran": "Qur'an"}
    assert bot._parse_glossary("") == {}
    with pytest.raises(ValueError, match="wrong=right"):
        bot._parse_glossary("Gott")
    assert bot._parse_seed_context('[["a", "b"]]') == [("a", "b")]
    with pytest.raises(ValueError, match="JSON"):
        bot._parse_seed_context("not json")
    with pytest.raises(ValueError, match="empty source or target"):
        bot._parse_seed_context('[["a", " "]]')
