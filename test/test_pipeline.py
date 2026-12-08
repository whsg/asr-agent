"""Pipeline behaviour tests for bot.py, run with stubbed models (see conftest).

The point of these tests is the scheduling, not the model quality: they prove
that the stages really overlap, that real-time playout cannot stall the GPU
stages (the regression that made the spoken output drift further behind with
every turn), and that the agent catches up when it falls behind.
"""
from __future__ import annotations

import asyncio
import json
import time
from types import SimpleNamespace

import numpy as np
import pytest


# ---------------------------------------------------------------------------
# Fakes
# ---------------------------------------------------------------------------


class FakeAsr:
    def __init__(self, seconds: float = 0.10) -> None:
        self.seconds = seconds
        self.calls: list[tuple[float, float]] = []

    def transcribe(self, audio: np.ndarray) -> str:
        start = time.monotonic()
        time.sleep(self.seconds)
        self.calls.append((start, time.monotonic()))
        return "الحمد لله رب العالمين"


class FakeTranslator:
    """Emits fixed pieces with a delay so token streaming can be observed."""

    PIECES = [
        "Lob sei Gott, dem Herrn ",
        "der Welten. ",
        "Wir preisen Ihn und ",
        "bitten Ihn um Beistand. ",
        "Friede sei mit euch.",
    ]

    def __init__(self, gap: float = 0.04) -> None:
        self.gap = gap
        self.contexts: list[list[tuple[str, str]]] = []

    def stream(self, text: str, context, emit) -> None:
        self.contexts.append(list(context))
        for piece in self.PIECES:
            time.sleep(self.gap)
            emit(piece)


class FakeSpeech:
    def __init__(self, seconds: float = 0.08, audio_seconds: float = 0.5) -> None:
        self.seconds = seconds
        self.audio_seconds = audio_seconds
        self.texts: list[str] = []
        self.calls: list[tuple[float, float]] = []

    def synthesize(self, text: str) -> np.ndarray:
        start = time.monotonic()
        time.sleep(self.seconds)
        self.calls.append((start, time.monotonic()))
        self.texts.append(text)
        return np.zeros(int(24_000 * self.audio_seconds), dtype=np.float32)


class FakeParticipant:
    def __init__(self) -> None:
        self.messages: list[tuple[str, str]] = []

    async def publish_data(self, payload, *, reliable, destination_identities, topic):
        self.messages.append((topic, payload))


class FakeRoom:
    def __init__(self) -> None:
        self.local_participant = FakeParticipant()


class RealtimeAudioSource:
    """Mimics LiveKit's AudioSource: capture_frame blocks at playback speed."""

    def __init__(self, frame_seconds: float = 0.02) -> None:
        self.frame_seconds = frame_seconds
        self.frames = 0
        self.busy_until = 0.0

    async def capture_frame(self, _frame) -> None:
        self.frames += 1
        await asyncio.sleep(self.frame_seconds)
        self.busy_until = time.monotonic()


class CountingAudioSource:
    """Counts how much audio was pushed, without waiting for playback."""

    def __init__(self) -> None:
        self.samples = 0

    async def capture_frame(self, frame) -> None:
        self.samples += frame.samples_per_channel


def make_pipeline(bot, *, asr=None, translator=None, speech=None, source=None, concurrency=2):
    room = FakeRoom()
    audio_source = source if source is not None else RealtimeAudioSource()
    pipeline = bot.Pipeline(
        asr or FakeAsr(),
        translator or FakeTranslator(),
        speech or FakeSpeech(),
        room,
        audio_source,
        bot.GpuScheduler(concurrency),
    )
    pipeline.audio_enabled["speaker"] = True
    return pipeline, room, audio_source


def utterance(bot, index: int, seconds: float = 1.0):
    return bot.Turn(
        identity="speaker",
        utterance_id=f"t{index}",
        audio=np.zeros(int(bot.SAMPLE_RATE * seconds), dtype=np.float32),
        captured_at=time.monotonic(),
    )


# ---------------------------------------------------------------------------
# Chunking
# ---------------------------------------------------------------------------


def test_first_chunk_is_released_early(bot):
    text = "Lob sei Gott, dem Herrn der Welten. Wir preisen Ihn und bitten Ihn um Beistand."
    chunk, rest = bot.split_speakable(text, 0, flush=False)
    assert chunk == "Lob sei Gott, dem Herrn der Welten."
    assert rest.strip().startswith("Wir preisen")


def test_short_buffer_keeps_buffering(bot):
    chunk, rest = bot.split_speakable("Lob sei Gott,", 0, flush=False)
    assert chunk == ""
    assert rest == "Lob sei Gott,"


def test_flush_returns_everything(bot):
    chunk, rest = bot.split_speakable("  ein Rest ohne Punkt", 1, flush=True)
    assert chunk == "ein Rest ohne Punkt"
    assert rest == ""


def test_long_run_without_punctuation_breaks_on_a_word(bot):
    text = ("wort " * 80).strip()
    chunk, rest = bot.split_speakable(text, 1, flush=False)
    assert chunk
    assert len(chunk) <= bot.TTS_MAX_CHUNK_CHARS
    assert not chunk.endswith("wor")
    assert rest.strip()


# ---------------------------------------------------------------------------
# GPU scheduler
# ---------------------------------------------------------------------------


def test_scheduler_serves_critical_work_before_interim(bot):
    async def scenario():
        scheduler = bot.GpuScheduler(1)
        order: list[str] = []

        async with scheduler.reserve(bot.PRIO_TURN):
            # Both queue up behind the held slot; priority decides who is next.
            interim = asyncio.create_task(hold(scheduler, bot.PRIO_INTERIM, "interim", order))
            await asyncio.sleep(0.02)
            speech = asyncio.create_task(hold(scheduler, bot.PRIO_SPEECH, "speech", order))
            await asyncio.sleep(0.02)
        await asyncio.gather(interim, speech)
        return order

    async def hold(scheduler, priority, label, order):
        async with scheduler.reserve(priority):
            order.append(label)
            await asyncio.sleep(0)

    assert asyncio.run(scenario()) == ["speech", "interim"]


def test_scheduler_releases_slots_after_cancellation(bot):
    async def scenario():
        scheduler = bot.GpuScheduler(1)
        async with scheduler.reserve(bot.PRIO_TURN):
            waiter = asyncio.create_task(enter(scheduler))
            await asyncio.sleep(0.02)
            waiter.cancel()
            with pytest.raises(asyncio.CancelledError):
                await waiter
        # The slot must be free again for the next job.
        async with scheduler.reserve(bot.PRIO_TURN):
            return True

    async def enter(scheduler):
        async with scheduler.reserve(bot.PRIO_TURN):
            await asyncio.sleep(1)

    assert asyncio.run(asyncio.wait_for(scenario(), 2))


# ---------------------------------------------------------------------------
# Segmentation
# ---------------------------------------------------------------------------


def test_segmenter_cuts_on_trailing_silence(bot):
    segmenter = bot.Segmenter()
    rng = np.random.default_rng(1)
    loud = (rng.standard_normal(bot.SAMPLE_RATE * 3) * 0.5).astype(np.float32)
    quiet = np.zeros(bot.SAMPLE_RATE, dtype=np.float32)

    finished = segmenter.feed(loud)
    assert finished == []
    assert segmenter.speaking

    finished = segmenter.feed(quiet)
    assert len(finished) == 1
    assert finished[0] is not None and finished[0].size > 0
    assert not segmenter.speaking


def test_a_mid_sentence_pause_does_not_end_the_utterance(bot):
    """A preacher pausing for effect must not be split into fragments.

    Fragmenting costs twice: the translator loses sentence context, and every
    extra turn pays the TTS engine's fixed per-call cost, which is what pushed
    synthesis past real time and made whole turns get skipped.
    """
    segmenter = bot.Segmenter()
    rng = np.random.default_rng(3)

    def speech(seconds):
        return (rng.standard_normal(int(bot.SAMPLE_RATE * seconds)) * 0.5).astype(np.float32)

    def silence(seconds):
        return np.zeros(int(bot.SAMPLE_RATE * seconds), dtype=np.float32)

    finished = []
    # One sentence spoken as: 1 s speech, short breath, 1 s speech, short breath.
    for part in (speech(1.0), silence(0.5), speech(1.0), silence(0.5)):
        finished += segmenter.feed(part)
    assert finished == [], "a 0.5 s breath must not close a short segment"
    assert segmenter.speaking

    # The real end of the sentence: a long pause.
    finished += segmenter.feed(silence(1.5))
    assert len(finished) == 1, "the sentence should arrive as exactly one utterance"
    assert finished[0] is not None
    # Everything spoken is in that single utterance, pauses included.
    assert finished[0].size / bot.SAMPLE_RATE > 2.0


def test_a_long_segment_still_ends_on_a_short_pause(bot):
    """Latency must not suffer once a full clause has been spoken."""
    segmenter = bot.Segmenter()
    rng = np.random.default_rng(4)
    seconds = bot.MIN_SENTENCE_SECONDS + 1.0
    long_speech = (rng.standard_normal(int(bot.SAMPLE_RATE * seconds)) * 0.5).astype(np.float32)
    pause = (bot.END_SILENCE_SECONDS + bot.SHORT_SEGMENT_SILENCE_SECONDS) / 2

    assert segmenter.feed(long_speech) == []
    finished = segmenter.feed(np.zeros(int(bot.SAMPLE_RATE * pause), dtype=np.float32))
    assert len(finished) == 1 and finished[0] is not None


def test_snapshot_is_cached_until_new_audio_arrives(bot):
    segmenter = bot.Segmenter()
    rng = np.random.default_rng(2)
    segmenter.feed((rng.standard_normal(bot.SAMPLE_RATE // 2) * 0.5).astype(np.float32))
    first = segmenter.snapshot()
    assert first is segmenter.snapshot()
    segmenter.feed((rng.standard_normal(bot.VAD_CHUNK * 4) * 0.5).astype(np.float32))
    assert segmenter.snapshot() is not first


def test_segmenter_marks_a_forced_split_as_mid_sentence(bot):
    segmenter = bot.Segmenter()
    rng = np.random.default_rng(5)
    endless = (rng.standard_normal(int(bot.SAMPLE_RATE * (bot.MAX_UTTERANCE_SECONDS + 1))) * 0.5)
    assert len(segmenter.feed(endless.astype(np.float32))) == 1
    assert segmenter.forced_cuts == [True]

    assert len(segmenter.feed(np.zeros(bot.SAMPLE_RATE * 2, dtype=np.float32))) == 1
    assert segmenter.forced_cuts == [False], "a pause is a natural end"


# ---------------------------------------------------------------------------
# Sentence assembly
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("text, forced, incomplete", [
    ("إن الله يأمر بالعدل والإحسان", False, False),
    ("إن الله يأمر بالعدل.", False, False),
    ("الحمد لله.", False, False),  # short, but explicitly finished
    ("أيها الناس اتقوا الله و", False, True),
    ("ونستعينه ونستغفره ونعوذ بالله من", False, True),
    ("وَمَنْ يَتَّقِ اللَّهَ يَجْعَلْ لَهُ مَخْرَجًا وَ", False, True),  # vowelled
    ("إن الذين آمنوا وعملوا الصالحات الذين", False, True),
    ("قال رسول الله صلى الله عليه وسلم:", False, True),
    ("فاتقوا الله عباد الله،", False, True),
    ("الحمد لله", False, True),  # too little to translate on its own
    ("إن الله يأمر بالعدل والإحسان.", True, True),  # forced split beats the period
])
def test_incomplete_fragments_are_recognised(bot, text, forced, incomplete):
    assert (bot.incomplete_reason(text, forced) is not None) is incomplete


class ScriptedAsr(FakeAsr):
    def __init__(self, texts):
        super().__init__(seconds=0.01)
        self.texts = list(texts)

    def transcribe(self, audio):
        super().transcribe(audio)
        return self.texts.pop(0)


def assemble(bot, pipeline, translator, turns, wait: float):
    async def scenario():
        workers = pipeline.workers()
        try:
            for turn in turns:
                pipeline.asr_queue.put_nowait(turn)
            deadline = time.monotonic() + wait
            while time.monotonic() < deadline:
                await asyncio.sleep(0.02)
        finally:
            for worker in workers:
                worker.cancel()
            await asyncio.gather(*workers, return_exceptions=True)

    asyncio.run(scenario())
    return translator.texts


class RecordingTranslator(FakeTranslator):
    def __init__(self):
        super().__init__(gap=0.0)
        self.texts: list[str] = []

    def stream(self, text, context, emit):
        self.texts.append(text)
        super().stream(text, context, emit)


def test_a_cut_sentence_is_translated_once_with_its_continuation(bot):
    translator = RecordingTranslator()
    asr = ScriptedAsr(["أيها الناس اتقوا الله و", "اعلموا أنكم ملاقوه"])
    pipeline, room, _ = make_pipeline(bot, asr=asr, translator=translator)
    pipeline.audio_enabled["speaker"] = False
    first, second = utterance(bot, 0, 12.0), utterance(bot, 1, 2.0)
    first.forced_cut = True

    texts = assemble(bot, pipeline, translator, [first, second], wait=0.5)

    assert texts == ["أيها الناس اتقوا الله و اعلموا أنكم ملاقوه"]
    sent = [json.loads(p) for topic, p in room.local_participant.messages
            if topic == bot.TRANSLATION_TOPIC]
    assert {m["id"] for m in sent} == {"t0"}, "one translation line for the assembled sentence"
    # The browser folds both caption lines into that row and knows it is complete.
    assert sent[-1]["final"] is True and sent[-1]["parts"] == ["t0", "t1"]


def test_a_fragment_without_continuation_is_still_translated(bot, monkeypatch):
    """Nothing is ever lost: silence releases a held fragment after the hold time."""
    monkeypatch.setattr(bot, "SENTENCE_HOLD_SECONDS", 0.2)
    translator = RecordingTranslator()
    pipeline, _, _ = make_pipeline(bot, asr=ScriptedAsr(["فاتقوا الله عباد الله،"]),
                                   translator=translator)
    pipeline.audio_enabled["speaker"] = False
    assert assemble(bot, pipeline, translator, [utterance(bot, 0)], wait=0.6) == [
        "فاتقوا الله عباد الله،"]
    assert not pipeline._held


def test_a_held_fragment_waits_while_the_speaker_is_still_talking(bot, monkeypatch):
    monkeypatch.setattr(bot, "SENTENCE_HOLD_SECONDS", 0.05)
    translator = RecordingTranslator()
    pipeline, _, _ = make_pipeline(bot, asr=ScriptedAsr(["ونعوذ بالله من"]), translator=translator)
    pipeline.audio_enabled["speaker"] = False
    pipeline.speakers["track"] = SimpleNamespace(identity="speaker", speaking=True)

    assert assemble(bot, pipeline, translator, [utterance(bot, 0)], wait=0.4) == []
    assert pipeline._held["speaker"].source_text == "ونعوذ بالله من"


@pytest.mark.parametrize("text, cleaned", [
    ("@@@فراغ", ""),
    (" ... ", ""),
    ("السلام عليكم @@@فراغ", "السلام عليكم"),
])
def test_no_speech_placeholders_are_removed_from_the_transcript(bot, text, cleaned):
    assert bot.clean_transcript(text) == cleaned


def test_a_segment_without_speech_is_neither_captioned_nor_translated(bot, monkeypatch):
    monkeypatch.setattr(bot, "SENTENCE_HOLD_SECONDS", 0.05)
    translator = RecordingTranslator()
    pipeline, room, _ = make_pipeline(bot, asr=ScriptedAsr(["@@@فراغ"]), translator=translator)

    assert assemble(bot, pipeline, translator, [utterance(bot, 0)], wait=0.3) == []
    assert not pipeline._held
    finals = [json.loads(p) for topic, p in room.local_participant.messages
              if topic == bot.TRANSCRIPT_TOPIC]
    assert [(m["type"], m["text"]) for m in finals] == [("final", "")], \
        "an empty final removes the caption line in the browser"


# ---------------------------------------------------------------------------
# Pipeline
# ---------------------------------------------------------------------------


def run_turns(bot, pipeline, count: int, timeout: float = 20.0):
    """Pushes `count` utterances through the pipeline and waits for the audio."""

    async def scenario():
        workers = pipeline.workers()
        done: list[float] = []
        original = pipeline._log_turn

        def record(turn):
            done.append(time.monotonic())
            original(turn)

        pipeline._log_turn = record
        start = time.monotonic()
        try:
            for index in range(count):
                pipeline.asr_queue.put_nowait(utterance(bot, index))
            deadline = start + timeout
            while len(done) < count and time.monotonic() < deadline:
                await asyncio.sleep(0.02)
        finally:
            for worker in workers:
                worker.cancel()
            await asyncio.gather(*workers, return_exceptions=True)
        return start, done

    return asyncio.run(scenario())


def test_turns_are_translated_and_spoken_in_order(bot):
    speech = FakeSpeech()
    pipeline, room, _ = make_pipeline(bot, speech=speech)
    _, done = run_turns(bot, pipeline, 2)

    assert len(done) == 2
    assert speech.texts, "no speech was synthesised"
    # Every piece of every turn's translation is spoken exactly once, in order.
    spoken = " ".join(speech.texts).split()
    assert spoken == "".join(FakeTranslator.PIECES).split() * 2
    translations = [p for topic, p in room.local_participant.messages if topic == bot.TRANSLATION_TOPIC]
    assert translations[-1].count("Friede sei mit euch") == 1


def test_streaming_starts_speaking_before_the_translation_is_finished(bot):
    speech = FakeSpeech()
    pipeline, _, _ = make_pipeline(bot, speech=speech)
    run_turns(bot, pipeline, 1)
    # The translator emits five pieces; a non-streaming pipeline would call the
    # TTS exactly once with the whole text.
    assert len(speech.texts) >= 2
    assert speech.texts[0] != "".join(FakeTranslator.PIECES).strip()


def test_realtime_playout_does_not_stall_the_gpu_stages(bot):
    """Regression test for the ever-growing audio lag.

    Playout runs in real time. If it shares the loop with the translation stage
    (or holds a GPU slot), every turn adds its full playback duration to the
    next turn's latency and the agent drifts behind for good.
    """
    translator = FakeTranslator()
    speech = FakeSpeech(audio_seconds=0.6)
    pipeline, _, source = make_pipeline(bot, translator=translator, speech=speech)

    translated_at: list[float] = []
    original = pipeline._translate

    async def record(turn):
        await original(turn)
        translated_at.append(time.monotonic())

    pipeline._translate = record
    start, done = run_turns(bot, pipeline, 3)

    assert len(done) == 3
    compute_time = translated_at[-1] - start
    playout_time = done[-1] - start
    total_audio = speech.audio_seconds * len(speech.texts)

    # All GPU work finishes while the first turns are still being played back.
    assert compute_time < playout_time, (compute_time, playout_time)
    # And the real-time playback, not the GPU, is what sets the total duration.
    assert playout_time >= total_audio * 0.8, (playout_time, total_audio)
    assert compute_time < total_audio * 0.8, (compute_time, total_audio)


def test_pipeline_overlaps_asr_and_speech_of_different_turns(bot):
    asr = FakeAsr(seconds=0.15)
    speech = FakeSpeech(seconds=0.15, audio_seconds=0.2)
    pipeline, _, _ = make_pipeline(bot, asr=asr, speech=speech)
    run_turns(bot, pipeline, 3)

    def overlaps(a, b):
        return a[0] < b[1] and b[0] < a[1]

    assert any(
        overlaps(asr_call, tts_call) for asr_call in asr.calls for tts_call in speech.calls
    ), "ASR and TTS never ran at the same time - the stages are still serialised"


def test_translation_context_is_interleaved_source_and_target(bot):
    translator = FakeTranslator()
    pipeline, _, _ = make_pipeline(bot, translator=translator)
    run_turns(bot, pipeline, 2)

    assert translator.contexts[0] == []
    assert len(translator.contexts[1]) == 1
    source, target = translator.contexts[1][0]
    assert source == "الحمد لله رب العالمين"
    assert target == "".join(FakeTranslator.PIECES).strip()


@pytest.mark.parametrize("prefix_cache, sizes", [
    # Sliding window: after the first two turns every prompt changes at its start.
    (False, [0, 1, 2, 2, 2, 2, 2]),
    # llama.cpp: grows to twice the window, then drops back to the newest turns,
    # so in between each prompt extends the previous one.
    (True, [0, 1, 2, 3, 4, 2, 3]),
])
def test_translation_context_window(bot, prefix_cache, sizes):
    context = bot.TranslationContext(2, prefix_cache=prefix_cache)
    seen = []
    for turn in range(len(sizes)):
        seen.append(list(context))
        context.append((f"s{turn}", f"t{turn}"))
    assert [len(item) for item in seen] == sizes
    assert seen[-1][-1] == ("s5", "t5"), "the newest turn is always kept"
    if prefix_cache:
        assert seen[3] == seen[2] + [("s2", "t2")], "prompt extends the previous one"


def test_disabled_translation_context_stays_empty(bot):
    context = bot.TranslationContext(0, prefix_cache=True)
    context.append(("s", "t"))
    assert list(context) == []


class ThinkingTranslator:
    """Emits each scripted output in pieces, one script per generate() call."""

    def __init__(self, *outputs, template="{% if enable_thinking %}{% endif %}"):
        self.backend = "qwen"
        self.tokenizer = SimpleNamespace(chat_template=template)
        self.outputs = list(outputs)
        self.thinking = []

    def generate(self, text, context, emit, thinking=False):
        self.thinking.append(thinking)
        output = self.outputs.pop(0)
        for start in range(0, len(output), 5):  # splits </think> across pieces
            emit(output[start:start + 5])


def test_reasoning_is_never_captioned_or_spoken(bot, monkeypatch):
    monkeypatch.setattr(bot, "TRANSLATION_THINKING", "low")
    translator = ThinkingTranslator("Kontext: Ermahnung zur Pflicht.\n</think>\n\nFürchtet Allah.")
    pieces = []
    bot.stream_translation(translator, "فاتقوا الله", [], pieces.append)
    assert "".join(pieces) == "Fürchtet Allah."
    assert translator.thinking == [True]


def test_unfinished_reasoning_falls_back_to_a_direct_translation(bot, monkeypatch, caplog):
    monkeypatch.setattr(bot, "TRANSLATION_THINKING", "low")
    translator = ThinkingTranslator("Ich überlege noch und noch", "Fürchtet Allah.")
    pieces = []
    with caplog.at_level("WARNING", logger="asr-bot"):
        bot.stream_translation(translator, "فاتقوا الله", [], pieces.append)
    assert "".join(pieces) == "Fürchtet Allah."
    assert translator.thinking == [True, False]
    assert "TRANSLATION_THINKING_TOKENS" in caplog.text


def test_template_without_thinking_mode_translates_directly(bot, monkeypatch):
    monkeypatch.setattr(bot, "TRANSLATION_THINKING", "low")
    translator = ThinkingTranslator("Fürchtet Allah.", template="{{ messages }}")
    pieces = []
    bot.stream_translation(translator, "فاتقوا الله", [], pieces.append)
    assert "".join(pieces) == "Fürchtet Allah."
    assert translator.thinking == [False]


def test_thinking_reaches_the_template_with_its_own_budget(bot, monkeypatch):
    monkeypatch.setattr(bot, "TRANSLATION_THINKING", "low")
    calls = {}

    def render(messages, **kwargs):
        calls.update(kwargs)
        return "rendered"

    owner = SimpleNamespace(backend="qwen", tokenizer=SimpleNamespace(apply_chat_template=render))
    bot.chat_inputs(owner, "فاتقوا الله", [], thinking=True)
    assert calls["enable_thinking"] is True and calls["reasoning_effort"] == "low"
    assert bot.translation_budget(10, thinking=True) == (
        bot.translation_budget(10) + bot.TRANSLATION_THINKING_TOKENS)


def test_the_final_translation_is_never_overwritten_by_a_partial(bot):
    """The browser replaces a line by id, so the last message must be complete."""

    class SlowParticipant(FakeParticipant):
        async def publish_data(self, payload, *, reliable, destination_identities, topic):
            # Partials are published while the GPU stage streams; a slow link
            # must not let one of them land after the final text.
            await asyncio.sleep(0.05)
            self.messages.append((topic, payload))

    pipeline, room, _ = make_pipeline(bot)
    room.local_participant = SlowParticipant()
    run_turns(bot, pipeline, 1)

    translations = [p for topic, p in room.local_participant.messages if topic == bot.TRANSLATION_TOPIC]
    assert translations, "no translation was published"
    assert "Friede sei mit euch" in translations[-1]


def test_chunking_never_loses_text(bot):
    """Property check: the spoken chunks must reassemble the full translation.

    This is the direct guard against truncated speech output - whatever the
    translator produces has to leave the splitter exactly once, in order.
    """
    import random

    rng = random.Random(7)
    words = ["Lob", "sei", "Gott", "dem", "Herrn", "der", "Welten", "wahrlich",
             "Barmherzigen", "und", "Beistand", "Gesandten", "gepriesen"]
    enders = [". ", "! ", "? ", "; ", ", ", " ", ": "]

    for _ in range(200):
        text = ""
        for _ in range(rng.randint(1, 40)):
            text += rng.choice(words) + rng.choice(enders)
        # Stream it piece by piece exactly as the translator would.
        buffer = ""
        chunks: list[str] = []
        index = 0
        position = 0
        while position < len(text):
            step = rng.randint(2, 9)
            buffer += text[position:position + step]
            position += step
            while True:
                chunk, buffer = bot.split_speakable(buffer, index, flush=False)
                if not chunk:
                    break
                index += 1
                chunks.append(chunk)
        rest = bot.final_chunks(buffer, index)
        chunks.extend(rest)
        assert " ".join(chunks).split() == text.split(), text
        assert all(len(chunk) <= bot.TTS_MAX_CHUNK_CHARS for chunk in rest), text


def test_chunks_grow_so_a_turn_needs_few_tts_calls(bot):
    """Every TTS call re-synthesises the reference clip, so calls are costly.

    The first chunk stays short for a fast start, but later chunks must grow,
    otherwise a long sentence fans out into many calls and synthesis falls
    behind real time - which is what made whole turns get skipped.
    """
    sentence = "Lob sei Gott, dem Herrn der Welten, dem Barmherzigen und dem Gnaedigen. "
    text = sentence * 8  # ~580 characters
    chunks: list[str] = []
    buffer = text
    index = 0
    while True:
        chunk, buffer = bot.split_speakable(buffer, index, flush=False)
        if not chunk:
            break
        index += 1
        chunks.append(chunk)
    rest, _ = bot.split_speakable(buffer, index, flush=True)
    if rest:
        chunks.append(rest)

    assert " ".join(chunks).split() == text.split()
    assert len(chunks) <= 5, f"{len(chunks)} TTS calls for {len(text)} characters is too many"
    assert len(chunks[0]) <= bot.TTS_MAX_CHUNK_CHARS // 2, "the first chunk must stay short"
    assert len(chunks[2]) > len(chunks[0]), "later chunks must grow"


def test_a_translation_without_punctuation_is_still_cut_into_speakable_chunks(bot):
    """One 34-second TTS call cost a live run a 47-second backlog.

    Without sentence punctuation nothing triggers a streaming cut, so the whole
    translation used to reach the TTS as a single flushed chunk.
    """
    text = " ".join(["Wort"] * 300)
    chunks = bot.final_chunks(text, 0)

    assert " ".join(chunks).split() == text.split()
    assert all(len(chunk) <= bot.TTS_MAX_CHUNK_CHARS for chunk in chunks)
    assert len(chunks) > 1


def test_unpronounceable_chunks_never_reach_the_tts(bot):
    """Phonon raises on text without a single alphanumeric character."""
    assert not bot.is_speakable("...")
    assert not bot.is_speakable(" » – , ")
    assert bot.is_speakable("Ja.")

    async def scenario():
        speech = FakeSpeech()
        pipeline, _, _ = make_pipeline(bot, speech=speech)
        worker = asyncio.create_task(pipeline.run_tts())
        turn = utterance(bot, 0)
        pipeline.tts_queue.put_nowait((turn, "...", False))
        pipeline.tts_queue.put_nowait((turn, "Guten Morgen.", True))
        await asyncio.wait_for(pipeline.tts_queue.join(), timeout=2)
        worker.cancel()
        await asyncio.gather(worker, return_exceptions=True)
        return speech.texts

    assert asyncio.run(scenario()) == ["Guten Morgen."]


def test_a_single_turn_is_never_cut_in_half(bot, monkeypatch):
    """Losing a whole sentence is recoverable; half a sentence is not."""
    pipeline, _, _ = make_pipeline(bot)
    monkeypatch.setattr(bot, "MAX_AUDIO_BACKLOG_SECONDS", 2.0)
    turn = utterance(bot, 0)
    one_second = np.zeros(bot.AUDIO_SAMPLE_RATE, dtype=np.float32)

    for _ in range(4):
        pipeline._enqueue_playout(bot.AudioChunk(turn, one_second, last=False))
    pipeline._enqueue_playout(bot.AudioChunk(turn, one_second, last=True))

    remaining = []
    while not pipeline.playout_queue.empty():
        remaining.append(pipeline.playout_queue.get_nowait())
    assert len(remaining) == 5, "the only queued turn must survive intact"
    assert remaining[-1].last


def test_whole_turns_are_skipped_when_the_agent_falls_behind(bot, monkeypatch):
    pipeline, _, _ = make_pipeline(bot)
    monkeypatch.setattr(bot, "MAX_AUDIO_BACKLOG_SECONDS", 4.0)
    one_second = np.zeros(bot.AUDIO_SAMPLE_RATE, dtype=np.float32)
    turns = [utterance(bot, index) for index in range(4)]
    pipeline._playing_turn = turns[0].utterance_id

    for turn in turns:
        pipeline._enqueue_playout(bot.AudioChunk(turn, one_second, last=False))
        pipeline._enqueue_playout(bot.AudioChunk(turn, one_second, last=True))

    remaining = []
    while not pipeline.playout_queue.empty():
        remaining.append(pipeline.playout_queue.get_nowait())
    survivors = {chunk.turn.utterance_id for chunk in remaining}

    assert pipeline._playout_backlog <= 4.0
    # The turn being spoken and the newest turn are always kept ...
    assert turns[0].utterance_id in survivors
    assert turns[-1].utterance_id in survivors
    # ... and whatever was skipped was skipped completely.
    for turn in turns:
        chunks = [c for c in remaining if c.turn.utterance_id == turn.utterance_id]
        assert len(chunks) in (0, 2), "a turn was cut in half"


# ---------------------------------------------------------------------------
# Catching up by speaking faster
# ---------------------------------------------------------------------------


def tone(bot, seconds: float, hz: float = 140.0) -> np.ndarray:
    """A buzz close to a speaking voice, so splice artefacts are measurable."""
    t = np.arange(int(bot.AUDIO_SAMPLE_RATE * seconds)) / bot.AUDIO_SAMPLE_RATE
    return (0.4 * np.sin(2 * np.pi * hz * t)).astype(np.float32)


def dominant_hz(bot, audio: np.ndarray) -> float:
    spectrum = np.abs(np.fft.rfft(audio * np.hanning(audio.size)))
    return float(np.fft.rfftfreq(audio.size, 1 / bot.AUDIO_SAMPLE_RATE)[int(np.argmax(spectrum))])


@pytest.mark.parametrize("speed", [1.1, 1.25, 1.5])
def test_time_stretch_shortens_the_audio_but_not_the_pitch(bot, speed):
    """The whole point over plain resampling: a faster speaker, not a chipmunk."""
    audio = tone(bot, 3.0)
    out = bot.time_stretch(audio, speed)

    assert np.isfinite(out).all()
    assert out.size == pytest.approx(audio.size / speed, rel=0.05)
    assert dominant_hz(bot, out) == pytest.approx(dominant_hz(bot, audio), abs=2.0)
    loudness = lambda x: float(np.sqrt(np.mean(np.square(x))))  # noqa: E731
    assert loudness(out) == pytest.approx(loudness(audio), rel=0.2)


@pytest.mark.parametrize("seconds", [1.0, 3.0, 6.0])
@pytest.mark.parametrize("speed", [1.1, 1.25, 1.35])
def test_time_stretch_still_reaches_the_end_of_the_audio(bot, seconds, speed):
    """The failure that cut off the ends of spoken sentences.

    Output *length* alone proves nothing here: it follows from the frame count
    whether or not the read position ever reached the input's tail. So mark the
    last 150 ms and check the mark actually comes out.
    """
    rate = bot.AUDIO_SAMPLE_RATE
    audio = np.zeros(int(rate * seconds), dtype=np.float32)
    marker = int(0.15 * rate)
    audio[-marker:] = tone(bot, 0.15, hz=900.0)

    out = bot.time_stretch(audio, speed)

    assert float(np.sqrt(np.mean(out[-marker:] ** 2))) > 0.2, "the tail never made it out"
    loud = np.nonzero(np.abs(out) > 0.05)[0]
    assert loud.size and (loud[-1] + 1) / out.size > 0.95, "playback stops short of the end"


def test_time_stretch_leaves_normal_speed_untouched(bot):
    audio = tone(bot, 1.0)
    assert bot.time_stretch(audio, 1.0) is audio


def test_a_turn_reports_how_much_german_it_made_per_second_of_arabic(bot, caplog):
    """The ratio that decides whether the agent can keep up at all.

    Above 1.0 the backlog grows on every continuous minute no matter how fast
    the models are, so it belongs in the per-turn line, not in a later symptom.
    """
    pipeline, _, _ = make_pipeline(bot)
    turn = utterance(bot, 0, seconds=2.0)
    turn.chunks = 1
    turn.tts_ms = 500.0
    turn.audio_seconds = 6.0

    with caplog.at_level("INFO", logger="asr-bot"):
        pipeline._log_turn(turn)

    assert "3.00x speech" in caplog.text
    assert "6.0s of German for 2.0s of Arabic" in caplog.text


def test_playout_speed_ramps_up_only_once_the_agent_is_behind(bot, monkeypatch):
    pipeline, _, _ = make_pipeline(bot)
    monkeypatch.setattr(bot, "SPEEDUP_BACKLOG_SECONDS", 2.0)
    monkeypatch.setattr(bot, "MAX_AUDIO_BACKLOG_SECONDS", 10.0)
    monkeypatch.setattr(bot, "MAX_PLAYOUT_SPEED", 1.25)

    pipeline._playout_backlog = 1.5
    assert pipeline._playout_speed() == 1.0, "no speed-up while the agent keeps up"
    pipeline._playout_backlog = 6.0
    assert 1.0 < pipeline._playout_speed() < 1.25
    # Full speed exactly where dropping would otherwise start.
    pipeline._playout_backlog = 10.0
    assert pipeline._playout_speed() == pytest.approx(1.25)


def play_backlog(bot, max_speed: float) -> tuple[float, float]:
    """Plays four queued seconds and returns (samples pushed, speed used)."""

    async def scenario():
        source = CountingAudioSource()
        pipeline, _, _ = make_pipeline(bot, source=source)
        worker = asyncio.create_task(pipeline.run_playout())
        turn = utterance(bot, 0)
        one_second = tone(bot, 1.0)
        for index in range(4):
            pipeline._enqueue_playout(bot.AudioChunk(turn, one_second, last=index == 3))
        await pipeline.playout_queue.join()
        worker.cancel()
        await asyncio.gather(worker, return_exceptions=True)
        return source.samples, turn.played_speed

    return asyncio.run(scenario())


def test_a_backlog_is_spoken_faster_instead_of_being_skipped(bot, monkeypatch):
    """Dropping is the last resort: a skipped sentence is content, lost for good.

    The listener tolerates a quicker interpreter, so a backlog is first paid for
    with tempo - only what tempo cannot absorb reaches _drop_backlog().
    """
    monkeypatch.setattr(bot, "SPEEDUP_BACKLOG_SECONDS", 0.5)
    monkeypatch.setattr(bot, "MAX_AUDIO_BACKLOG_SECONDS", 6.0)

    monkeypatch.setattr(bot, "MAX_PLAYOUT_SPEED", 1.0)
    baseline, baseline_speed = play_backlog(bot, 1.0)
    monkeypatch.setattr(bot, "MAX_PLAYOUT_SPEED", 1.25)
    caught_up, speed = play_backlog(bot, 1.25)

    assert baseline_speed == 1.0
    assert 1.0 < speed <= 1.25
    assert caught_up < baseline, "the same four seconds must leave sooner"
    # Every chunk still went out; only its duration changed.
    assert caught_up > baseline / 1.25



# ---------------------------------------------------------------------------
# Length control
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("lag, limit", [
    (1.0, None),  # in step: translated freely
    (6.0, 7),  # 1 s beyond SPEECH_LAG_SECONDS: 3 s of speech left for this turn
    (20.0, 5),  # far behind: condensed, but never below MIN_LENGTH_RATIO
])
def test_the_word_limit_follows_the_lag(bot, monkeypatch, lag, limit):
    monkeypatch.setattr(bot, "SPEECH_LAG_SECONDS", 5.0)
    monkeypatch.setattr(bot, "MIN_LENGTH_RATIO", 0.6)
    monkeypatch.setattr(bot, "TRANSLATION_MIN_WORDS", 3)
    assert bot.length_limit(4.0, lag, 8, words_per_second=2.4, words_per_source_word=1.4) == limit


def test_a_lagging_voice_asks_for_a_shorter_rendering(bot, monkeypatch):
    monkeypatch.setattr(bot, "LENGTH_CONTROL", True)
    monkeypatch.setattr(bot, "SPEECH_LAG_SECONDS", 5.0)
    translator = RecordingTranslator()
    pipeline, _, _ = make_pipeline(bot, translator=translator)
    pipeline._playout_backlog = 20.0
    source = "إن الله يأمر بالعدل والإحسان وإيتاء ذي القربى"

    async def scenario():
        for index, voiced in enumerate((True, False, True)):
            turn = utterance(bot, index, seconds=4.0)
            turn.source_text = source
            turn.wants_audio = voiced
            await pipeline._translate(turn)

    asyncio.run(scenario())

    voiced, captions_only, _ = translator.texts
    assert voiced.startswith(source) and "at most 5 words" in voiced
    assert captions_only == source, "captions without a voice are never shortened"
    # Each prompt is repeated exactly as sent, so llama.cpp can extend its cache.
    assert [sent for sent, _ in translator.contexts[2]] == [voiced, captions_only]


def test_the_backlog_shrinks_while_a_chunk_is_playing(bot):
    """The lag must be current mid-chunk, not only once a long chunk has ended."""
    seen: list[float] = []

    class Probe(CountingAudioSource):
        async def capture_frame(self, frame) -> None:
            await super().capture_frame(frame)
            seen.append(pipeline._playout_backlog)

    pipeline, _, _ = make_pipeline(bot, source=Probe())

    async def scenario():
        worker = asyncio.create_task(pipeline.run_playout())
        one_second = np.zeros(bot.AUDIO_SAMPLE_RATE, dtype=np.float32)
        pipeline._enqueue_playout(bot.AudioChunk(utterance(bot, 0), one_second, last=True))
        await pipeline.playout_queue.join()
        worker.cancel()
        await asyncio.gather(worker, return_exceptions=True)

    asyncio.run(scenario())

    assert seen[25] == pytest.approx(0.5, abs=0.03), "half played, half still owed"
    assert pipeline._playout_backlog == pytest.approx(0.0, abs=1e-6)


# ---------------------------------------------------------------------------
# Streaming ASR
# ---------------------------------------------------------------------------


def test_a_word_is_fixed_once_two_passes_agree(bot):
    state = bot.StreamingTranscript()
    state.update(["إن", "الله"], 1.0)
    assert state.committed == []
    state.update(["إن", "الله", "يأمر"], 2.0)
    assert state.committed == ["إن", "الله"]


def test_a_pass_that_splits_a_fixed_word_differently_repeats_and_skips_nothing(bot):
    state = bot.StreamingTranscript()
    state.update(["إن", "الله", "يأمر", "بالعدل"], 0.0)
    state.update(["إن", "الله", "يأمر", "بالعدل", "و"], 0.0)
    assert state.committed == ["إن", "الله", "يأمر", "بالعدل"]
    # The fixed part comes back one word longer; the new words still line up.
    state.update(["إن", "ال", "له", "يأمر", "بالعدل", "والإحسان"], 0.0)
    state.update(["إن", "ال", "له", "يأمر", "بالعدل", "والإحسان", "وإيتاء"], 0.0)
    assert state.committed == ["إن", "الله", "يأمر", "بالعدل", "والإحسان"]


def test_a_final_mark_where_the_clip_ended_does_not_split_the_sentence(bot):
    """Cohere puts a period wherever the audio ends; the next pass hears on."""
    state = bot.StreamingTranscript()
    for words in (["إن", "الله", "يأمر", "بالعدل."],
                  ["إن", "الله", "يأمر", "بالعدل", "والإحسان"],
                  ["إن", "الله", "يأمر", "بالعدل", "والإحسان", "وإيتاء"]):
        state.update(words, 0.0)
    assert state.sentences() == []
    assert state.committed[-2:] == ["بالعدل", "والإحسان"]


def test_a_sentence_is_released_once_the_words_after_its_mark_are_fixed(bot):
    state = bot.StreamingTranscript()
    for words in (["الحمد", "لله", "رب", "العالمين."],
                  ["الحمد", "لله", "رب", "العالمين.", "أما"],
                  ["الحمد", "لله", "رب", "العالمين.", "أما", "بعد"]):
        state.update(words, 0.0)
    assert state.sentences() == ["الحمد لله رب العالمين."]
    assert state.rest() == "أما"


def test_audio_behind_a_translated_sentence_is_dropped(bot):
    state = bot.StreamingTranscript()
    first, second = np.zeros(16_000, dtype=np.float32), np.ones(8_000, dtype=np.float32)
    state.add_segment(first)
    state.cuts[0] = ["الحمد", "لله", "رب", "العالمين."]
    state.add_segment(second)
    for words in (["الحمد", "لله", "رب", "العالمين.", "أما"],
                  ["الحمد", "لله", "رب", "العالمين.", "أما", "بعد"]):
        state.update(words, 0.0)
    state.sentences()
    state.trim()
    assert len(state.segments) == 1 and state.segments[0] is second
    assert state.committed == ["أما"] and state.emitted == 0


class StreamSpeaker:
    """The parts of SpeakerStream the streaming stage uses, without a VAD thread."""

    def __init__(self) -> None:
        self.identity = "speaker"
        self.speaking = False
        self.pending_chunks = 0
        self.ids = iter(f"s{index}" for index in range(100))
        self.utterance_id = next(self.ids)

    def snapshot(self):
        return None

    def next_utterance(self) -> None:
        self.utterance_id = next(self.ids)


class TranscriptByLength(FakeAsr):
    """Answers with the transcript scripted for the audio heard so far."""

    def __init__(self, texts: dict[int, str]) -> None:
        super().__init__(seconds=0.01)
        self.texts = texts

    def transcribe(self, audio):
        super().transcribe(audio)
        return self.texts[audio.size]


def stream(bot, monkeypatch, texts, segments, gap=0.05, wait=0.8):
    monkeypatch.setattr(bot, "STREAMING_ASR", True)
    monkeypatch.setattr(bot, "STREAM_PAUSE_SECONDS", 0.0)
    monkeypatch.setattr(bot, "STREAM_END_SILENCE_SECONDS", 0.3)
    monkeypatch.setattr(bot, "STREAM_HOLD_SECONDS", 0.5)
    translator = RecordingTranslator()
    pipeline, room, _ = make_pipeline(bot, asr=TranscriptByLength(texts), translator=translator)
    pipeline.audio_enabled["speaker"] = False
    speaker = StreamSpeaker()

    async def scenario():
        workers = pipeline.workers()
        try:
            for samples in segments:
                pipeline.on_utterance(speaker, np.zeros(samples, dtype=np.float32), time.monotonic())
                await asyncio.sleep(gap)
            await asyncio.sleep(wait)
        finally:
            for worker in workers:
                worker.cancel()
            await asyncio.gather(*workers, return_exceptions=True)

    asyncio.run(scenario())
    return translator.texts, room


def test_a_pause_mid_sentence_no_longer_cuts_it(bot, monkeypatch):
    """The segment-by-segment path translated "إن الله يأمر بالعدل." on its own."""
    texts, _ = stream(bot, monkeypatch, {
        16_000: "إن الله يأمر بالعدل.",
        32_000: "إن الله يأمر بالعدل والإحسان وإيتاء ذي القربى.",
    }, segments=[16_000, 16_000])
    assert texts == ["إن الله يأمر بالعدل والإحسان وإيتاء ذي القربى."]


def test_two_sentences_without_a_pause_are_translated_separately(bot, monkeypatch):
    texts, room = stream(bot, monkeypatch, {
        16_000: "الحمد لله رب العالمين. أما بعد فاتقوا الله.",
    }, segments=[16_000])
    assert texts == ["الحمد لله رب العالمين.", "أما بعد فاتقوا الله."]
    finals = [json.loads(p) for topic, p in room.local_participant.messages
              if topic == bot.TRANSCRIPT_TOPIC and json.loads(p)["type"] == "final"]
    translated = {json.loads(p)["id"] for topic, p in room.local_participant.messages
                  if topic == bot.TRANSLATION_TOPIC}
    assert [m["text"] for m in finals] == texts
    assert translated == {m["id"] for m in finals}, "each sentence keeps its own row"
