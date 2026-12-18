"""Lot A2 : hallucinations Whisper, alignement forcé, indicateurs audio pour le LLM, cold open et 2 segments."""

import json
import shutil
import subprocess
from pathlib import Path

import pytest

from videocam.config import HighlightsConfig, RenderConfig, TranscribeConfig
from videocam.hallucinations import clean_transcript
from videocam.highlights import (
    CLIP_SCHEMA,
    SEGMENT_CLIP_SCHEMA,
    LLMResponse,
    LLMUsage,
    build_system_prompt,
    format_lines,
    parse_clips,
    refine_clips,
    select_highlights,
    user_text,
)
from videocam.models import Clip, Segment, Transcript, VideoMeta, Word
from videocam.render import cold_open_span, ordered_pieces, timeline_words

needs_ffmpeg = pytest.mark.skipif(not shutil.which("ffmpeg"), reason="ffmpeg absent")


def seg(a, b, text, p=0.9, nsp=0.1):
    words = [Word(a + i * (b - a) / max(1, len(text.split())), a + (i + 1) * (b - a) / max(1, len(text.split())) - 0.02,
                  t, p) for i, t in enumerate(text.split())]
    return Segment(a, b, text, words, nsp)


# ------------------------------------------------------------------ hallucinations


def test_hallucination_filter_removes_silence_phrases_and_loops():
    tr = Transcript("fr", 60.0, [
        seg(0, 5, "Bonjour à tous, on parle de sommeil."),
        seg(5.2, 8, "Merci d'avoir regardé cette vidéo de Paul.", p=0.95, nsp=0.0),   # vraie phrase, enchaînée
        seg(8.1, 9, "D'accord."), seg(9.1, 10, "D'accord."), seg(10.1, 11, "D'accord."), seg(11.1, 12, "D'accord."),
        seg(12.2, 20, "Et donc la règle c'est quatorze heures."),
        seg(40, 42, "Sous-titres réalisés par la communauté d'Amara.org", p=0.3),     # isolée, peu sûre
    ])
    off, n = clean_transcript(tr, TranscribeConfig())
    assert n == 0 and len(off.segments) == len(tr.segments)                         # défaut : rien ne change
    cleaned, n = clean_transcript(tr, TranscribeConfig(hallucination_filter=True))
    texts = [s.text for s in cleaned.segments]
    assert "Sous-titres réalisés par la communauté d'Amara.org" not in texts
    assert "Merci d'avoir regardé cette vidéo de Paul." in texts                     # pas d'indice de silence
    assert texts.count("D'accord.") == 1 and n == 4


def test_low_probability_words_dropped_only_when_known():
    tr = Transcript("en", 10, [Segment(0, 3, "a b c", [Word(0, 1, "a", 0.9), Word(1, 2, "b", 0.05),
                                                      Word(2, 3, "c", None)])])
    cleaned, n = clean_transcript(tr, TranscribeConfig(min_word_probability=0.2))
    assert [w.text for w in cleaned.words] == ["a", "c"] and n == 1 and cleaned.segments[0].text == "a c"


def test_transcript_cache_keeps_probabilities_and_reads_old_files(tmp_path, monkeypatch):
    from types import SimpleNamespace

    from videocam import transcribe as tmod

    fake_word = SimpleNamespace(start=0.0, end=0.4, word=" Salut", probability=0.873)
    fake_seg = SimpleNamespace(start=0.0, end=0.4, text=" Salut", words=[fake_word], no_speech_prob=0.02)

    class Model:
        def transcribe(self, path, **kw):
            return iter([fake_seg]), SimpleNamespace(language="fr", duration=1.0)

    monkeypatch.setattr(tmod, "_load_model", lambda *a: Model())
    monkeypatch.setattr(tmod, "_resolve_device", lambda cfg: ("cpu", "int8"))
    cache = tmp_path / "t.json"
    tr = tmod.transcribe(tmp_path / "a.wav", TranscribeConfig(batch_size=1), cache=cache)
    assert tr.words[0].probability == 0.873 and tr.segments[0].no_speech_prob == 0.02
    payload = json.loads(cache.read_text())
    for w in payload["segments"][0]["words"]:
        w.pop("probability")                                           # ancien cache, sans probabilités
    payload["segments"][0].pop("no_speech_prob")
    assert Transcript.from_dict(payload).words[0].probability is None


# ------------------------------------------------------------------ alignement forcé


def test_align_spans_replaces_only_matching_passages(tmp_path, monkeypatch):
    from videocam import align

    words = [Word(10.0, 10.5, "un"), Word(10.6, 11.0, "deux"), Word(30.0, 30.4, "trois")]
    tr = Transcript("fr", 60.0, [Segment(10, 11, "un deux", words[:2]), Segment(30, 30.4, "trois", words[2:])])
    monkeypatch.setattr(align, "_extract", lambda *a: None)

    class Fake:
        def __init__(self):
            self.texts = []

        def align(self, wav, text, language):
            self.texts.append((text, language))
            n = len(text.split())
            return [{"start": 1.1 + i * 0.4, "end": 1.4 + i * 0.4, "text": t} for i, t in enumerate(text.split())][:n]

    fake = Fake()
    new, n = align.align_spans(tmp_path / "a.wav", tr, [(10.0, 11.0)], TranscribeConfig(forced_alignment=True), fake)
    assert n == 2 and fake.texts == [("un deux", "fra")]
    assert (new.words[0].start, new.words[0].end) == (10.1, 10.4) and new.words[2].start == 30.0   # 9 s + 1,1 s

    class Wrong(Fake):
        def align(self, wav, text, language):
            return [{"start": 0.1, "end": 0.2, "text": "un"}]

    assert align.align_spans(tmp_path / "a.wav", tr, [(10.0, 11.0)], TranscribeConfig(), Wrong())[1] == 0
    assert align.align_spans(tmp_path / "a.wav", Transcript("xx", 60, tr.segments), [(10, 11)],
                             TranscribeConfig(), fake)[1] == 0                       # langue non prise en charge

    def missing(device):
        raise ImportError("ctc_forced_aligner")

    monkeypatch.setattr(align, "_aligner", missing)
    assert align.align_spans(tmp_path / "a.wav", tr, [(10.0, 11.0)], TranscribeConfig())[1] == 0


# ------------------------------------------------------------------ indicateurs audio


@needs_ffmpeg
def test_audio_cues_from_synthetic_audio(tmp_path):
    from videocam.audiocues import audio_envelope, line_cues

    wav = tmp_path / "talk.wav"
    # 0-4 s parole normale (-20 dB), 4-8 s parole forte (-6 dB), 8-10 s silence puis bruit fort (réaction),
    # 10.5-14 s parole normale
    expr = ("if(lt(t,4),0.1*sin(2*PI*220*t),if(lt(t,8),0.5*sin(2*PI*220*t),"
            "if(between(t,8.3,9.8),0.15*(random(0)-0.5)*2,if(gt(t,10.5),0.1*sin(2*PI*220*t),0))))")
    subprocess.run(["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-f", "lavfi", "-i",
                    f"aevalsrc='{expr}':s=16000:d=14", str(wav)], check=True)
    env = audio_envelope(wav)
    assert abs(len(env.db) * env.hop - 14.0) < 0.1
    lines = [(0.0, 3.9, "une phrase calme de six mots"), (4.0, 7.9, "UNE PHRASE FORTE DE SIX MOTS"),
             (10.5, 13.9, "et puis on continue tranquillement"), (14.0, 15.0, "un deux trois quatre cinq six sept")]
    cues = line_cues(lines, env)
    assert "loud" in cues[(4.0, 7.9)] and "reaction" in cues[(4.0, 7.9)]
    assert "fast" in cues[(14.0, 15.0)] and (0.0, 3.9) not in cues
    text = format_lines(lines, cues)
    assert "[4.0-7.9] UNE PHRASE FORTE DE SIX MOTS {loud +" in text and "[0.0-3.9] une phrase calme de six mots\n" in text


def test_prompt_unchanged_when_flags_off_and_cues_reach_llm():
    base = build_system_prompt(HighlightsConfig(), "fr")
    assert "audio cues" not in base and "segments:" not in base
    on = build_system_prompt(HighlightsConfig(audio_cues=True, multi_segment=True), "fr")
    assert "audio cues in braces" in on and "exactly 2 segments" in on

    words = [Word(i * 0.5, i * 0.5 + 0.4, "mot" + ("." if i % 8 == 7 else "")) for i in range(120)]
    tr = Transcript("fr", 60.0, [Segment(0, 60, "x", words)])
    seen = []

    class Prov:
        def complete(self, *, system, user, schema, cfg):
            seen.append((user_text(user), schema))
            return LLMResponse('{"clips": []}', "end_turn", usage=LLMUsage(model=cfg.model, calls=1))

    meta = VideoMeta("v", "u", "T", "C", "", 60.0)
    cues = {(0.0, 3.9): "{loud +7dB}"}
    select_highlights(meta, tr, HighlightsConfig(), provider=Prov(), audio_cues=cues)
    select_highlights(meta, tr, HighlightsConfig(audio_cues=True, multi_segment=True), provider=Prov(), audio_cues=cues)
    assert "{loud +7dB}" not in seen[0][0] and seen[0][1] is CLIP_SCHEMA
    assert "[0.0-3.9] mot mot mot mot mot mot mot mot. {loud +7dB}" in seen[1][0] and seen[1][1] is SEGMENT_CLIP_SCHEMA


# ------------------------------------------------------------------ 2 segments et cold open


def _talk(n: int = 160) -> Transcript:
    words = [Word(i * 0.5, i * 0.5 + 0.4, "mot" + ("." if i % 6 == 5 else "")) for i in range(n)]
    return Transcript("fr", n * 0.5, [Segment(0, n * 0.5, "x", words)])


def test_two_segment_clips_are_validated():
    payload = json.dumps({"clips": [{"start": 9.0, "end": 60.0, "title": "t", "hook": "h", "description": "d",
                                     "hashtags": [], "score": 90, "reason": "r",
                                     "segments": [{"start": 9.0, "end": 24.0}, {"start": 42.0, "end": 60.0}]}]})
    raw = parse_clips(payload)
    assert raw[0].segments == [(9.0, 24.0), (42.0, 60.0)]
    on = HighlightsConfig(multi_segment=True, min_duration=20, max_duration=40)
    clip = refine_clips(raw, _talk(), on)[0]
    assert len(clip.segments) == 2 and clip.start == clip.segments[0][0] and clip.end == clip.segments[1][1]
    assert clip.segments[0][1] < clip.segments[1][0] - 1.0
    off = refine_clips(raw, _talk(), HighlightsConfig(min_duration=20, max_duration=60))[0]
    assert off.segments == []                                                     # défaut : d'un seul tenant
    collé = [Clip(9, 40, "t", "", "", [], 90, "", segments=[(9.0, 24.0), (24.2, 40.0)])]  # rien de retiré entre
    assert all(c.segments == [] for c in refine_clips(collé, _talk(), on))


def test_cold_open_and_timeline_words():
    words = [Word(0.2, 0.6, "Début."), Word(1.0, 1.5, "milieu"), Word(5.0, 5.4, "Et"), Word(5.5, 6.0, "voilà"),
             Word(6.1, 6.9, "la chute.")]
    span = cold_open_span(words, 7.2)
    assert span == (4.95, 7.05)                                       # commence sur « Et », début de phrase
    pieces = ordered_pieces([(0.0, 7.2)], [span, (0.0, 7.2)])
    assert pieces == [(4.95, 7.05), (0.0, 7.2)]
    tl = timeline_words(words, pieces)
    assert [w.text for w in tl[:3]] == ["Et", "voilà", "la chute."] and tl[3].text == "Début."
    assert tl[3].start == pytest.approx(2.1 + 0.2, abs=1e-3)
    assert cold_open_span([Word(0.1, 0.3, "seul")], 7.2) is None
    # jump-cuts combinés aux morceaux : on garde l'intersection, dans l'ordre demandé
    assert ordered_pieces([(0.0, 2.0), (3.0, 7.2)], [(5.0, 7.0), (0.0, 7.2)]) == \
        [(5.0, 7.0), (0.0, 2.0), (3.0, 7.2)]


@needs_ffmpeg
def test_render_two_segments_and_cold_open(tmp_path, monkeypatch):
    from videocam import render
    from videocam.smoke import make_test_clip

    src = make_test_clip(tmp_path / "src.mp4", seconds=12, width=1280, height=720)
    monkeypatch.setattr(render, "ensure_face_model", lambda d: None)
    seen = []
    real = render.build_ass
    monkeypatch.setattr(render, "build_ass", lambda w, *a, **k: seen.append([x.text for x in w]) or real(w, *a, **k))
    words = [Word(1.0 + i * 0.5, 1.4 + i * 0.5, f"m{i}" + ("." if i % 4 == 3 else "")) for i in range(20)]

    def dur(p: Path) -> float:
        return float(subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0",
                                     str(p)], capture_output=True, text=True).stdout)

    cfg = RenderConfig(layout="blur", encoder="x264", cut_refine=False)
    two = Clip(1.0, 10.9, "t", "", "", [], 90, "", segments=[(1.0, 4.4), (7.0, 10.9)])
    render.render_clip(src, two, words, tmp_path / "two.mp4", cfg, tmp_path / "w", tmp_path / "m")
    assert abs(dur(tmp_path / "two.mp4") - (3.4 + 3.9)) < 0.15
    assert "m8" not in seen[-1] and "m6" in seen[-1] and "m12" in seen[-1]       # digression (4,4-7 s) retirée
    one = Clip(1.0, 10.9, "t", "", "", [], 90, "")
    render.render_clip(src, one, words, tmp_path / "cold.mp4", cfg.model_copy(update={"cold_open": True}),
                       tmp_path / "w", tmp_path / "m")
    assert 9.9 + 2.0 - 0.15 < dur(tmp_path / "cold.mp4") < 9.9 + 3.0 + 0.15
    assert seen[-1][0] != "m0" and seen[-1].count("m19.") == 2                   # la chute d'abord, puis tout


def test_pipeline_runs_new_steps(tmp_path, monkeypatch):
    pytest.importorskip("cv2")
    from videocam import pipeline
    from videocam.config import WorkerConfig
    from videocam.smoke import make_test_clip

    if not shutil.which("ffmpeg"):
        pytest.skip("ffmpeg absent")
    src = make_test_clip(tmp_path / "src.mp4", seconds=6, width=1280, height=720)
    words = [Word(0.5, 0.9, "un"), Word(1.0, 1.4, "moment.")]
    tr = Transcript("fr", 6.0, [Segment(0.5, 1.4, "un moment.", words),
                                Segment(5.0, 5.8, "Merci d'avoir regardé !", [Word(5.0, 5.8, "Merci", 0.2)])])
    monkeypatch.setattr(pipeline, "transcribe", lambda *a, **k: tr)
    got: dict = {}

    def fake_select(meta, transcript, cfg, **kw):
        got.update(cues=kw.get("audio_cues"), segs=[s.text for s in transcript.segments])
        return [Clip(0.5, 4.5, "Un", "", "", [], 90, "")]

    monkeypatch.setattr(pipeline, "select_highlights", fake_select)
    monkeypatch.setattr(pipeline, "align_spans", lambda audio, t, spans, cfg: got.update(spans=spans) or (t, 2))
    monkeypatch.setattr("videocam.render.ensure_face_model", lambda d: None)
    cfg = WorkerConfig.model_validate({
        "workdir": str(tmp_path / "data"), "render": {"encoder": "x264", "layout": "blur"},
        "transcribe": {"hallucination_filter": True, "forced_alignment": True},
        "highlights": {"audio_cues": True}})
    pipe = pipeline.Pipeline(cfg)
    pipe.process(str(src))
    assert got["segs"] == ["un moment."] and isinstance(got["cues"], dict) and got["spans"] == [(0.5, 4.5)]
    stages = {r["stage"] for r in pipe.db.conn.execute("SELECT stage FROM timings")}
    assert {"audio_cues", "align"} <= stages


def test_bench_case_flag_no_longer_clashes_with_config():
    import click
    from typer.testing import CliRunner

    from videocam.cli import app

    # Sur GitHub Actions, Typer force la couleur : l'aide arrive avec des séquences ANSI qui coupent « --case »
    out = click.unstyle(CliRunner().invoke(app, ["bench", "--help"], terminal_width=200).output)
    assert "-k" in out and "--case" in out
