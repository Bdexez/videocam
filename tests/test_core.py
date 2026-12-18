import json
import re
from datetime import datetime
from zoneinfo import ZoneInfo

import pytest

from videocam.config import HighlightsConfig, IngestConfig, PlatformSchedule, RenderConfig
from videocam.highlights import (
    LLMResponse,
    LLMUsage,
    chunk_sentence_lines,
    clip_budget,
    format_transcript,
    parse_clips,
    refine_clips,
    select_highlights,
    sentence_lines,
)
from videocam.ingest import plan_sections
from videocam.models import Clip, Segment, Transcript, VideoMeta, Word
from videocam.publisher.scheduling import day_slots, due_slot, priority, social_caption, youtube_texts
from videocam.reframe import Face, Sample, plan_crop
from videocam.subtitles import ass_color, ass_time, build_ass, chunk_words, clip_words


def make_transcript() -> Transcript:
    text = ("Bonjour à tous. Aujourd'hui on parle d'un truc incroyable. Personne ne le sait mais "
            "les chats dorment seize heures par jour. C'est fou non ? Bref, passons à la suite.")
    words, t = [], 0.0
    for w in text.split():
        words.append(Word(t, t + 0.4, w))
        t += 0.5
    return Transcript("fr", t, [Segment(words[0].start, words[-1].end, text, words)])


# ------------------------------------------------------------------ sous-titres

def test_ass_helpers():
    assert ass_color("#FFE600") == "&H0000E6FF"
    assert ass_time(3725.456) == "1:02:05.46"


def test_chunks_respect_limits_and_punctuation():
    words = make_transcript().words
    chunks = chunk_words(words, max_words=3, max_chars=22)
    assert all(len(c) <= 3 for c in chunks)
    assert chunks[0][-1].text == "tous."  # coupure sur la ponctuation


def test_build_ass_highlights_each_word():
    words = clip_words(make_transcript().words, 1.0, 6.0)
    assert words[0].start >= 0
    ass = build_ass(words, 5.0, RenderConfig(), hook="Tu savais ça ?")
    dialogues = [line for line in ass.splitlines() if line.startswith("Dialogue: 0")]
    assert len(dialogues) == len(words)
    assert "TU SAVAIS ÇA ?" in ass


def test_subtitle_presets_safe_zones_and_watermark():
    from videocam.config import SubtitleStyle

    words = clip_words(make_transcript().words, 1.0, 5.0)
    # Preset hormozi + surcharge explicite de font
    st = SubtitleStyle(preset="hormozi", font="Inter", margin_v=100)
    assert st.highlight_color == "#00FF88" and st.max_words == 2 and st.font == "Inter"
    cfg = RenderConfig(subtitles=st, watermark_text="@MonCompte", watermark_opacity=0.4)
    ass = build_ass(words, 4.0, cfg, hook="Incroyable")
    # Safe zones : margin_v relevé >= 440 et margin_r >= 150
    sub_style = next(line for line in ass.splitlines() if line.startswith("Style: Sub,"))
    cols = sub_style.split(",")
    assert int(cols[20]) >= 150 and int(cols[21]) >= 440
    assert "Style: Watermark," in ass and "@MonCompte" in ass
    assert r"\fscx92\fscy92\t(0,180,\fscx100\fscy100)" in ass

    # Preset box active BorderStyle=3
    st_box = SubtitleStyle(preset="box")
    assert st_box.border_style == 3 and st_box.highlight_color == "#00E5FF"


def test_compute_kept_segments_and_remap_words():
    from videocam.render import compute_kept_segments, remap_words

    kept = compute_kept_segments(10.0, [(3.0, 5.0)], keep_s=0.4)
    assert kept == [(0.0, 3.2), (4.8, 10.0)]
    words = [Word(1.0, 1.5, "avant"), Word(5.5, 6.0, "après")]
    remapped = remap_words(words, kept)
    assert remapped[0].start == 1.0 and remapped[0].end == 1.5
    assert remapped[1].start == pytest.approx(3.9, abs=0.01)
    assert remapped[1].end == pytest.approx(4.4, abs=0.01)


# ------------------------------------------------------------------ sélection IA

def test_refine_snaps_to_sentences_and_drops_overlaps():
    tr = make_transcript()
    cfg = HighlightsConfig(min_duration=5, max_duration=20, min_score=50)
    raw = [
        Clip(2.3, 10.2, "Les chats", "Personne ne le sait", "", ["chat"], 90, ""),
        Clip(3.0, 12.0, "Doublon", "", "", [], 80, ""),        # chevauche le premier
        Clip(0.0, 10.0, "Faible", "", "", [], 30, ""),         # sous le score minimum
    ]
    out = refine_clips(raw, tr, cfg)
    assert [c.title for c in out] == ["Les chats"]
    first_word = next(w for w in tr.words if w.start >= out[0].start)
    assert first_word.text == "Aujourd'hui"           # recalé sur le début de phrase
    assert 10.4 <= out[0].end < 10.5                    # « ...jour. » inclus, mot suivant exclu


def test_parse_clips_tolerates_surrounding_text():
    clips = parse_clips('voici : {"clips": [{"start": 1, "end": 9, "title": "t", "hook": "h", '
                        '"description": "d", "hashtags": ["a"], "score": 80, "reason": "r"}]}')
    assert len(clips) == 1 and clips[0].score == 80


class FakeClient:
    """Imite client.beta.messages.stream(...) / client.messages.stream(...) du SDK Anthropic."""

    PAYLOAD = ('{"clips": [{"start": 2.3, "end": 17.2, "title": "Les chats", "hook": "Personne ne le sait", '
               '"description": "d", "hashtags": ["#chat"], "score": 88, "reason": "r"}]}')

    def __init__(self, stop_reason="end_turn"):
        self.calls = []
        client = self

        class _Stream:
            def __init__(self, kwargs):
                self.kwargs = kwargs

            def __enter__(self):
                return self

            def __exit__(self, *exc):
                return False

            def get_final_message(self):
                block = type("B", (), {"type": "text", "text": FakeClient.PAYLOAD})
                usage = type("U", (), {
                    "input_tokens": 1000, "output_tokens": 200,
                    "cache_read_input_tokens": 500, "cache_creation_input_tokens": 300,
                })()
                return type("R", (), {"content": [block], "stop_reason": client.stop_reason,
                                      "stop_details": None, "usage": usage})

        class _Msgs:
            def stream(self, **kwargs):
                client.calls.append(kwargs)
                return _Stream(kwargs)

        self.stop_reason = stop_reason
        self.messages = _Msgs()
        self.beta = type("Beta", (), {"messages": _Msgs()})()


def test_select_highlights_with_fake_api():
    meta = VideoMeta("id", "https://youtu.be/id", "Titre", "Chaîne", "", 60.0,
                     heatmap=[{"start_time": 5, "end_time": 8, "value": 1.0}])
    client = FakeClient()
    usage = LLMUsage()
    clips = select_highlights(meta, make_transcript(), HighlightsConfig(min_duration=5, max_duration=20),
                              client=client, extra_instructions="humour", usage_out=usage)
    assert len(clips) == 1 and clips[0].hashtags == ["chat"]
    call = client.calls[0]
    assert call["output_config"]["format"]["type"] == "json_schema"
    assert call["output_config"]["effort"] == "high"
    assert call["fallbacks"] == "default"
    content = call["messages"][0]["content"]
    assert "Video title: Titre" in content[0]["text"] and "Transcript:" in content[1]["text"]
    # Une seule fenêtre : rien à réutiliser, donc pas de point de cache en mode « auto »
    assert "cache_control" not in content[0]
    assert isinstance(call["system"], str) and "humour" in call["system"] and "Scoring grid" in call["system"]
    assert call["output_config"]["format"]["schema"]["required"] == ["clips"]
    assert usage.calls == 1 and usage.input_tokens == 1000 and usage.cache_read_tokens == 500
    assert usage.estimated_cost_usd > 0


def test_select_highlights_chunks_long_video_with_overlap_and_custom_provider(tmp_path):
    from videocam.db import WorkerDB

    # Construit une transcription de 90 min (5400 s) avec une phrase toutes les 10 s
    words = []
    for i in range(540):
        t0 = i * 10.0
        words.append(Word(t0, t0 + 4.0, f"Phrase{i}"))
        words.append(Word(t0 + 4.5, t0 + 9.0, "fin."))
    tr = Transcript("fr", 5400.0, [Segment(0.0, 5400.0, "long", words)])
    meta = VideoMeta("longvid", "https://youtu.be/longvid", "Podcast 90m", "Pod", "", 5400.0)

    lines = sentence_lines(tr)
    windows = chunk_sentence_lines(lines, window_s=1800.0, overlap_s=180.0)
    assert len(windows) >= 3
    # Vérifie que deux fenêtres consécutives se recouvrent bien
    assert windows[0][1] > windows[1][0]

    from videocam.highlights import RERANK_SCHEMA, user_text

    class FakeProvider:
        def __init__(self):
            self.prompts: list[str] = []
            self.reranks: list[str] = []

        def complete(self, *, system, user, schema: dict, cfg: HighlightsConfig) -> LLMResponse:
            if schema is RERANK_SCHEMA:   # re-classement final : on garde l'ordre des scores bruts
                self.reranks.append(user_text(user))
                ids = re.findall(r"\[(\d+)\] .*? window score (\d+)", user_text(user))
                ranking = [{"id": int(i), "score": int(sc)} for i, sc in ids]
                return LLMResponse(text=json.dumps({"ranking": ranking}), stop_reason="end_turn",
                                   usage=LLMUsage(model=cfg.model, input_tokens=800, output_tokens=60, calls=1))
            idx = len(self.prompts)
            self.prompts.append(user_text(user))
            # Fenêtre 0 et Fenêtre 1 proposent un clip chevauchant dans la zone de recouvrement (~1700s)
            if idx == 0:
                payload = '{"clips": [{"start": 100, "end": 130, "title": "Intro fort", "hook": "H1", "description": "d", "hashtags": ["a"], "score": 85, "reason": "r"}, {"start": 1680, "end": 1720, "title": "Overlap low", "hook": "H", "description": "d", "hashtags": [], "score": 75, "reason": "r"}]}'
            elif idx == 1:
                payload = '{"clips": [{"start": 1680, "end": 1720, "title": "Overlap high", "hook": "H2", "description": "d", "hashtags": ["b"], "score": 92, "reason": "r"}]}'
            else:
                payload = '{"clips": [{"start": 4500, "end": 4535, "title": "Final fort", "hook": "H3", "description": "d", "hashtags": ["c"], "score": 88, "reason": "r"}]}'
            return LLMResponse(text=payload, stop_reason="end_turn",
                               usage=LLMUsage(model=cfg.model, input_tokens=5000, output_tokens=300,
                                              cache_read_tokens=1000 if idx > 0 else 0, calls=1))

    prov = FakeProvider()
    usage = LLMUsage()
    cfg = HighlightsConfig(min_duration=20, max_duration=60, chunk_threshold_minutes=45,
                           chunk_window_minutes=30, chunk_overlap_minutes=3)
    clips = select_highlights(meta, tr, cfg, provider=prov, usage_out=usage)
    assert len(prov.prompts) == len(windows)
    assert all("Transcript window:" in p for p in prov.prompts)
    titles = [c.title for c in clips]
    assert "Overlap high" in titles and "Overlap low" not in titles
    assert "Intro fort" in titles and "Final fort" in titles
    assert len(prov.reranks) == 1 and "Overlap low" not in prov.reranks[0]   # doublon retiré avant
    assert usage.calls == len(windows) + 1 and usage.input_tokens == 5000 * len(windows) + 800

    # Enregistrement dans WorkerDB
    db = WorkerDB(tmp_path / "state.db")
    db.set_video("longvid", meta.url, "done")
    db.record_llm_usage("longvid", usage.model, calls=usage.calls, input_tokens=usage.input_tokens,
                        output_tokens=usage.output_tokens, cache_read_tokens=usage.cache_read_tokens,
                        estimated_cost_usd=usage.estimated_cost_usd)
    summary = db.llm_usage_summary("longvid")
    assert summary["calls"] == len(windows) + 1 and summary["estimated_cost_usd"] == pytest.approx(usage.estimated_cost_usd)


def test_select_highlights_handles_refusal():
    meta = VideoMeta("id", "https://youtu.be/id", "Titre", "Chaîne", "", 60.0)
    clips = select_highlights(meta, make_transcript(), HighlightsConfig(min_duration=5, max_duration=20),
                              client=FakeClient(stop_reason="refusal"))
    assert clips == []


def test_sentence_lines_give_precise_timestamps():
    lines = sentence_lines(make_transcript())
    assert lines[0][2] == "Bonjour à tous."
    assert lines[1][0] == 1.5 and lines[1][2].startswith("Aujourd'hui")
    assert "[1.5-" in format_transcript(make_transcript())


def test_clip_budget_scales_with_duration():
    cfg = HighlightsConfig(max_clips=8, minutes_per_clip=2.5)
    assert clip_budget(4 * 60, cfg) == 2
    assert clip_budget(3600, cfg) == 8
    assert clip_budget(3600, cfg, override=3) == 3
    assert clip_budget(30, cfg) == 1


# ------------------------------------------------------------------ recadrage

def test_plan_crop_holds_then_jumps():
    samples = [Sample(i / 3, 500.0 if i < 15 else 1400.0) for i in range(30)]
    samples[3] = Sample(1.0, None)                       # visage perdu un instant
    samples[7] = Sample(7 / 3, 560.0)                     # petit mouvement dans la zone morte
    plan = plan_crop(samples, 1920, 1080)
    assert plan.layout == "crop" and plan.crop_w == 608
    assert len(plan.keyframes) == 2
    assert plan.keyframes[1][0] == 5.0


def test_plan_crop_splits_two_speakers():
    a, b = Face(480, 400, 160, 200), Face(1440, 420, 150, 190)
    samples = [Sample(i / 3, a.cx, [a, b]) for i in range(30)]
    plan = plan_crop(samples, 1920, 1080)
    assert plan.layout == "split"
    (x1, y1, w1, h1), (x2, y2, w2, h2) = plan.regions
    assert x1 < x2 and abs(w1 / h1 - 9 / 8) < 0.02
    assert x1 <= 480 <= x1 + w1 and x2 <= 1440 <= x2 + w2
    assert plan_crop(samples, 1920, 1080, allow_split=False).layout == "crop"


def test_plan_crop_falls_back_to_blur_without_faces():
    plan = plan_crop([Sample(i / 3, None) for i in range(10)], 1920, 1080)
    assert plan.layout == "blur"


def test_select_active_speaker_follows_speaking_face():
    # Visage gauche plus grand (faces[0]), mais c'est le visage droit qui parle (activity élevée) puis inversion.
    samples = []
    for i in range(30):
        t = i / 3.0
        if i < 15:
            left = Face(400, 400, 180, 220, activity=0.002)
            right = Face(1400, 400, 140, 180, activity=0.05)
        else:
            left = Face(400, 400, 180, 220, activity=0.06)
            right = Face(1400, 400, 140, 180, activity=0.001)
        samples.append(Sample(t, left.cx, [left, right]))
    plan = plan_crop(samples, 1920, 1080, allow_split=False)
    assert plan.layout == "crop"
    assert len(plan.keyframes) == 2
    assert plan.keyframes[0][1] > 900          # commence cadré sur l'interlocuteur droit qui parle
    assert plan.keyframes[1][1] < 400          # bascule sur l'interlocuteur gauche quand il parle


def test_plan_crop_dynamic_transitions_between_crop_and_split():
    solo = Face(600, 400, 160, 200, activity=0.03)
    a, b = Face(420, 400, 160, 200, activity=0.02), Face(1480, 420, 150, 190, activity=0.03)
    samples = []
    for i in range(33):  # 11 s à 3 fps
        t = i / 3.0
        if i < 12:       # 0..4s : 1 personne
            samples.append(Sample(t, solo.cx, [solo]))
        elif i < 24:     # 4..8s : 2 personnes éloignées
            samples.append(Sample(t, a.cx, [a, b]))
        else:            # 8..11s : retour à 1 personne
            samples.append(Sample(t, solo.cx, [solo]))
    plan = plan_crop(samples, 1920, 1080, layout="auto", allow_split=True)
    assert plan.layout == "dynamic"
    assert [s.layout for s in plan.segments] == ["crop", "split", "crop"]
    assert plan.segments[0].start == 0.0 and plan.segments[-1].end is None
    assert len(plan.segments[1].regions) == 2


# ------------------------------------------------------------------ planification

TZ = ZoneInfo("Europe/Paris")


def _at(day: int, hh: int, mm: int = 0) -> datetime:
    return datetime(2026, 12, day, hh, mm, tzinfo=TZ)


def test_day_slots_explicit_and_auto():
    explicit = PlatformSchedule(slots=["18:00", "12:30"])
    assert [d.strftime("%H:%M") for d in day_slots(explicit, _at(2, 0).date(), TZ)] == ["12:30", "18:00"]
    auto = PlatformSchedule(window=("09:00", "21:00"), max_per_day=4)
    assert [d.strftime("%H:%M") for d in day_slots(auto, _at(2, 0).date(), TZ)] == ["10:30", "13:30", "16:30", "19:30"]


def test_due_slot_consumes_each_slot_once_and_caps_per_day():
    sched = PlatformSchedule(slots=["12:30", "18:00"], max_per_day=2, min_gap_minutes=30, grace_minutes=120)
    assert due_slot(sched, _at(2, 12, 0), [], None) is None                  # trop tôt
    slot = due_slot(sched, _at(2, 12, 40), [], None)
    assert datetime.fromtimestamp(slot, TZ).strftime("%H:%M") == "12:30"
    used = [(slot, slot + 60)]
    assert due_slot(sched, _at(2, 13, 30), used, slot + 60) is None          # déjà consommé
    assert due_slot(sched, _at(2, 15, 0), [], None) is None                  # créneau de 12:30 hors délai
    s2 = due_slot(sched, _at(2, 18, 5), used, slot + 60)
    assert datetime.fromtimestamp(s2, TZ).strftime("%H:%M") == "18:00"
    sched1 = sched.model_copy(update={"max_per_day": 1})
    assert due_slot(sched1, _at(2, 18, 5), used, slot + 60) is None          # plafond du jour atteint
    assert due_slot(sched, _at(2, 18, 5), used, _at(2, 18, 0).timestamp()) is None  # écart minimal


def test_due_slot_ignores_missing_dates_and_counts_publications_without_slot():
    schedule = PlatformSchedule(slots=["12:30"], max_per_day=1, grace_minutes=60)
    now = _at(2, 12, 40)
    assert due_slot(schedule, now, [(None, None)], None) == _at(2, 12, 30).timestamp()
    assert due_slot(schedule, now, [(None, _at(2, 10).timestamp())], None) is None


def test_priority_prefers_fresh_high_scores():
    assert priority(90, 0, 48) == 90
    assert priority(90, 48, 48) == 45
    assert priority(80, 1, 48) > priority(90, 30, 48)


def test_captions():
    meta = {"title": "Un <titre>", "description": "desc", "hashtags": ["chat", "fun"],
            "source_url": "https://youtube.com/watch?v=x", "source_channel": "Chaîne"}
    title, desc, tags = youtube_texts(meta, True, True)
    assert title == "Un titre #Shorts" and "Source : Chaîne" in desc and tags == ["chat", "fun"]
    assert social_caption(meta, False).count("#") == 2
    assert social_caption(meta, False, suffix="Abonne-toi").endswith("Abonne-toi")


# ------------------------------------------------------------------ téléchargement partiel

def test_plan_sections_merges_and_decides():
    cfg = IngestConfig(section_padding_s=2, sections_max_ratio=0.35)
    ranges = plan_sections([(100, 130), (135, 160), (1000, 1050)], 3600, cfg)
    assert ranges == [(98.0, 162.0), (998.0, 1052.0)]
    assert plan_sections([(0, 500)], 600, cfg) is None                       # presque toute la vidéo
    assert plan_sections([(0, 500)], 600, cfg.model_copy(update={"download_mode": "sections"})) == [(0.0, 502.0)]
    assert plan_sections([(10, 40)], 3600, cfg.model_copy(update={"download_mode": "full"})) is None
