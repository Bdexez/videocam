"""Tests d'intégration : rendu ffmpeg réel sur une vidéo synthétique, et API du publisher."""

import json
import shutil
import subprocess
from pathlib import Path

import pytest

from videocam.config import RenderConfig
from videocam.models import Clip, Word

needs_ffmpeg = pytest.mark.skipif(not shutil.which("ffmpeg"), reason="ffmpeg absent")


@pytest.fixture(scope="module")
def source_video(tmp_path_factory) -> Path:
    path = tmp_path_factory.mktemp("src") / "src.mp4"
    subprocess.run(["ffmpeg", "-hide_banner", "-loglevel", "error", "-y",
                    "-f", "lavfi", "-i", "testsrc2=s=1280x720:r=30:d=12",
                    "-f", "lavfi", "-i", "sine=frequency=440:d=12",
                    "-c:v", "libx264", "-preset", "ultrafast", "-c:a", "aac", "-shortest", str(path)], check=True)
    return path


def _probe(path: Path) -> dict:
    out = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "stream=codec_type,width,height:format=duration",
                          "-of", "json", str(path)], capture_output=True, text=True, check=True).stdout
    return json.loads(out)


@needs_ffmpeg
@pytest.mark.parametrize("layout", ["crop", "blur", "split"])
def test_render_vertical_clip(source_video, tmp_path, monkeypatch, layout):
    from videocam import reframe, render

    a, b = reframe.Face(250, 300, 90, 110), reframe.Face(1050, 320, 85, 105)
    captured_src_size = []
    monkeypatch.setattr(render, "ensure_face_model", lambda d: None)
    monkeypatch.setattr(render, "track_faces", lambda v, s, e, m, f, src_size=None: (
        captured_src_size.append(src_size) or [
            reframe.Sample(i / f, 300.0 if i < 9 else 900.0, [a, b] if layout == "split" else [])
            for i in range(int((e - s) * f))
        ]))
    words = [Word(2.2 + i * 0.4, 2.5 + i * 0.4, w) for i, w in enumerate("un test de rendu vertical".split())]
    clip = Clip(2.0, 8.0, "t", "Accroche", "", [], 90, "")
    out = tmp_path / f"{layout}.mp4"
    plan = render.render_clip(source_video, clip, words, out, RenderConfig(layout=layout, encoder="x264"),
                              tmp_path / "work", tmp_path / "models")
    if layout != "blur":
        assert captured_src_size == [(1280, 720)]
    info = _probe(out)
    video = next(s for s in info["streams"] if s["codec_type"] == "video")
    assert (video["width"], video["height"]) == (1080, 1920)
    assert any(s["codec_type"] == "audio" for s in info["streams"])
    assert abs(float(info["format"]["duration"]) - 6.0) < 0.15
    assert plan.layout == layout
    if layout == "crop":
        assert len(plan.keyframes) == 2
    if layout == "split":
        assert len(plan.regions) == 2


@needs_ffmpeg
def test_render_dynamic_crop_split_clip(source_video, tmp_path, monkeypatch):
    from videocam import reframe, render

    solo = reframe.Face(640, 300, 110, 130, activity=0.03)
    a, b = reframe.Face(240, 300, 95, 115, activity=0.02), reframe.Face(1040, 310, 90, 110, activity=0.03)
    monkeypatch.setattr(render, "ensure_face_model", lambda d: None)
    monkeypatch.setattr(render, "track_faces", lambda v, s, e, m, f, src_size=None: [
        reframe.Sample(i / f, solo.cx if i < 9 else a.cx, [solo] if i < 9 else [a, b])
        for i in range(int((e - s) * f))
    ])
    clip = Clip(2.0, 8.0, "Dyn", "Plan dynamique", "", [], 90, "")
    out = tmp_path / "dynamic.mp4"
    plan = render.render_clip(source_video, clip, [], out, RenderConfig(layout="auto", encoder="x264"),
                              tmp_path / "work", tmp_path / "models")
    assert plan.layout == "dynamic"
    assert [s.layout for s in plan.segments] == ["crop", "split"]
    info = _probe(out)
    video = next(s for s in info["streams"] if s["codec_type"] == "video")
    assert (video["width"], video["height"]) == (1080, 1920)
    assert abs(float(info["format"]["duration"]) - 6.0) < 0.25


@needs_ffmpeg
def test_iter_frames_samples_at_requested_rate(source_video):
    from videocam.reframe import iter_frames

    frames = list(iter_frames(source_video, 2.0, 3.0, 3.0, 320, 180))
    assert 8 <= len(frames) <= 10 and frames[0].shape == (180, 320, 3)


@needs_ffmpeg
def test_render_video_without_audio(tmp_path, monkeypatch):
    from videocam import render

    silent_src = tmp_path / "no_audio.mp4"
    subprocess.run(["ffmpeg", "-hide_banner", "-loglevel", "error", "-y",
                    "-f", "lavfi", "-i", "testsrc2=s=1280x720:r=30:d=4",
                    "-c:v", "libx264", "-preset", "ultrafast", "-an", str(silent_src)], check=True)
    info = render.probe_video(silent_src)
    assert info.has_audio is False and info.is_hdr is False
    monkeypatch.setattr(render, "ensure_face_model", lambda d: None)
    out = tmp_path / "out_silent.mp4"
    clip = Clip(0.5, 3.5, "Sans audio", "", "", [], 85, "")
    render.render_clip(silent_src, clip, [], out, RenderConfig(layout="blur", encoder="x264"),
                       tmp_path / "work", tmp_path / "models")
    out_info = render.probe_video(out)
    assert (out_info.width, out_info.height) == (1080, 1920)
    assert out_info.has_audio is False


@needs_ffmpeg
def test_render_hdr_converts_to_sdr(tmp_path, monkeypatch):
    from videocam import render

    hdr_src = tmp_path / "hdr.mp4"
    subprocess.run(["ffmpeg", "-hide_banner", "-loglevel", "error", "-y",
                    "-f", "lavfi", "-i", "testsrc2=s=1280x720:r=30:d=3",
                    "-f", "lavfi", "-i", "sine=frequency=440:d=3",
                    "-vf", "setparams=color_primaries=bt2020:color_trc=smpte2084:colorspace=bt2020nc,format=yuv420p10le",
                    "-c:v", "libx264", "-preset", "ultrafast",
                    "-x264-params", "colorprim=bt2020:transfer=smpte2084:colormatrix=bt2020nc",
                    "-c:a", "aac", "-shortest", str(hdr_src)], check=True)
    info = render.probe_video(hdr_src)
    assert info.is_hdr is True and info.color_transfer == "smpte2084"
    monkeypatch.setattr(render, "ensure_face_model", lambda d: None)
    out = tmp_path / "out_sdr.mp4"
    clip = Clip(0.2, 2.2, "HDR", "", "", [], 85, "")
    render.render_clip(hdr_src, clip, [], out, RenderConfig(layout="blur", encoder="x264"),
                       tmp_path / "work", tmp_path / "models")
    out_info = render.probe_video(out)
    assert (out_info.width, out_info.height) == (1080, 1920)
    assert out_info.is_hdr is False and out_info.pix_fmt == "yuv420p"


@needs_ffmpeg
def test_render_jump_cuts_watermark_and_bg_music_ducking(tmp_path, monkeypatch):
    from videocam import render
    from videocam.config import SubtitleStyle

    # Vidéo 6 s : son [0-2s], silence [2-4s], son [4-6s]
    src = tmp_path / "with_silence.mp4"
    subprocess.run([
        "ffmpeg", "-hide_banner", "-loglevel", "error", "-y",
        "-f", "lavfi", "-i", "testsrc2=s=1280x720:r=30:d=6",
        "-f", "lavfi", "-i", "sine=frequency=440:d=2",
        "-f", "lavfi", "-i", "anullsrc=r=48000:cl=stereo:d=2",
        "-f", "lavfi", "-i", "sine=frequency=660:d=2",
        "-filter_complex", "[1:a]aresample=48000,aformat=channel_layouts=stereo[a1];"
                           "[3:a]aresample=48000,aformat=channel_layouts=stereo[a3];"
                           "[a1][2:a][a3]concat=n=3:v=0:a=1[a]",
        "-map", "0:v", "-map", "[a]",
        "-c:v", "libx264", "-preset", "ultrafast", "-c:a", "aac", "-shortest", str(src),
    ], check=True)
    bgm = tmp_path / "bgm.m4a"
    subprocess.run([
        "ffmpeg", "-hide_banner", "-loglevel", "error", "-y",
        "-f", "lavfi", "-i", "sine=frequency=220:d=2",
        "-c:a", "aac", str(bgm),
    ], check=True)

    monkeypatch.setattr(render, "ensure_face_model", lambda d: None)
    words = [Word(0.2, 0.8, "Début"), Word(4.5, 5.2, "Reprise")]
    clip = Clip(0.0, 6.0, "Rhythmic", "Hook", "", [], 90, "")
    out = tmp_path / "styled.mp4"
    cfg = RenderConfig(
        layout="blur",
        encoder="x264",
        subtitles=SubtitleStyle(preset="hormozi"),
        trim_silences=True,
        jump_cut_source="silence",    # la piste test est un bip sans paroles : on teste ici silencedetect
        jump_protect_hook=False,      # le silence (2-4 s) tombe pendant l'accroche, protégée par défaut
        min_silence_s=0.8,
        silence_keep_s=0.3,
        watermark_text="@videocam",
        bg_music=str(bgm),
        bg_music_volume=0.15,
        bg_music_ducking=True,
    )
    render.render_clip(src, clip, words, out, cfg, tmp_path / "work", tmp_path / "models")
    info = _probe(out)
    video = next(s for s in info["streams"] if s["codec_type"] == "video")
    assert (video["width"], video["height"]) == (1080, 1920)
    assert any(s["codec_type"] == "audio" for s in info["streams"])
    dur = float(info["format"]["duration"])
    assert 3.8 <= dur <= 4.8  # le silence interne de 2 s a été raccourci à ~0.3 s


@needs_ffmpeg
def test_render_from_section_with_offset(source_video, tmp_path, monkeypatch):
    """Une section [4 s, 11 s] téléchargée seule : le clip 5-8 s doit en sortir avec la bonne durée."""
    from videocam import render

    section = tmp_path / "section.mp4"
    subprocess.run(["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-ss", "4", "-t", "7",
                    "-i", str(source_video), "-c", "copy", str(section)], check=True)
    monkeypatch.setattr(render, "ensure_face_model", lambda d: None)
    out = tmp_path / "off.mp4"
    clip = Clip(5.0, 8.0, "t", "", "", [], 90, "")
    render.render_clip(section, clip, [], out, RenderConfig(layout="blur", encoder="x264"),
                       tmp_path / "work", tmp_path / "models", offset=4.0)
    assert abs(float(_probe(out)["format"]["duration"]) - 3.0) < 0.15
    assert not list((tmp_path / "work").glob("*.ass"))          # fichiers temporaires nettoyés


@needs_ffmpeg
def test_pipeline_on_local_file(source_video, tmp_path, monkeypatch):
    from videocam import pipeline
    from videocam.config import WorkerConfig
    from videocam.models import Segment, Transcript

    words = [Word(1.0 + i * 0.5, 1.4 + i * 0.5, w) for i, w in enumerate("voici un moment fort.".split())]
    monkeypatch.setattr(pipeline, "transcribe", lambda *a, **k: Transcript("fr", 12.0, [Segment(1.0, 3.0, "x", words)]))
    monkeypatch.setattr(pipeline, "select_highlights", lambda *a, **k: [
        Clip(1.0, 4.0, "Premier", "", "", ["a"], 90, ""), Clip(6.0, 9.0, "Second", "", "", [], 80, "")])
    monkeypatch.setattr("videocam.render.ensure_face_model", lambda d: None)
    cfg = WorkerConfig.model_validate({"workdir": str(tmp_path / "data"),
                                       "render": {"encoder": "x264", "layout": "blur", "workers": 2}})
    pipe = pipeline.Pipeline(cfg)
    outputs = pipe.process(str(source_video))
    assert len(outputs) == 2 and all(o.exists() for o in outputs)
    assert source_video.exists()                                   # une source locale n'est jamais supprimée
    rows = pipe.db.unshipped_clips()
    meta = json.loads(rows[0]["meta"])
    assert meta["source_url"] is None and meta["clip_key"].startswith("local-")
    assert pipe.process(str(source_video)) == []                   # déjà traitée


FAKE_MP4 = b"\x00\x00\x00\x18ftypmp42\x00\x00\x00\x00mp42isom"


def test_publisher_receives_and_schedules(tmp_path, monkeypatch):
    pytest.importorskip("fastapi")
    from fastapi.testclient import TestClient

    cfg = tmp_path / "publisher.yaml"
    cfg.write_text(f"data_dir: {tmp_path / 'pub'}\npoll_seconds: 3600\n"
                   "public_base_url: http://testserver\n"
                   "tiktok:\n  enabled: false\n", encoding="utf-8")
    monkeypatch.setenv("VIDEOCAM_PUBLISHER_CONFIG", str(cfg))
    monkeypatch.setenv("VIDEOCAM_TOKEN", "secret")
    from videocam.publisher import server

    auth = {"Authorization": "Bearer secret"}
    with TestClient(server.app) as client:
        meta = {"title": "Mon clip", "hashtags": ["a"], "clip_key": "vid:12.00", "score": 80,
                "platforms": ["youtube", "tiktok", "instagram"]}
        r = client.post("/api/clips", data={"meta": json.dumps(meta)},
                        files={"file": ("c.mp4", FAKE_MP4, "video/mp4")})
        assert r.status_code == 401
        r = client.post("/api/clips", headers=auth,
                        data={"meta": json.dumps(meta)}, files={"file": ("c.mp4", FAKE_MP4, "video/mp4")})
        assert r.status_code == 200, r.text
        body = r.json()
        assert sorted(j["account"] for j in body["jobs"]) == ["instagram", "youtube"]  # tiktok désactivé
        # /media est protégé : accès direct refusé, accès par URL signée accepté
        assert client.get(f"/media/{body['file']}").status_code == 403
        signed_url = server.publisher.sign_media_url(body["file"])
        assert client.get(signed_url).content == FAKE_MP4
        # renvoi du même clip (le PC n'a pas reçu la réponse) : pas de doublon
        again = client.post("/api/clips", headers=auth, data={"meta": json.dumps(meta)},
                            files={"file": ("c.mp4", FAKE_MP4, "video/mp4")}).json()
        assert again["duplicate"] and again["file"] == body["file"]
        jobs = client.get("/api/jobs", headers=auth).json()
        assert len(jobs) == 2 and {j["status"] for j in jobs} == {"queued"}
        st = client.get("/api/status", headers=auth).json()
        yt = next(a for a in st["accounts"] if a["name"] == "youtube")
        assert yt["queued"] == 1 and yt["connected"] is False and yt["next_slot"]
        # ?key= ne donne plus accès : redirection vers /login
        r_no_auth = client.get("/dashboard?key=secret", follow_redirects=False)
        assert r_no_auth.status_code == 303 and r_no_auth.headers["location"].startswith("/login")
        # connexion par formulaire -> cookie HttpOnly SameSite=Lax
        assert client.post("/login", data={"token": "nope", "next": "/dashboard"}).status_code == 401
        r_login = client.post("/login", data={"token": "secret", "next": "/dashboard"}, follow_redirects=False)
        assert r_login.status_code == 303 and r_login.headers["location"] == "/dashboard"
        set_cookie = r_login.headers.get("set-cookie", "").lower()
        assert "httponly" in set_cookie and "samesite=lax" in set_cookie
        assert "Mon clip" in client.get("/dashboard").text
        assert "?key=" not in client.get("/dashboard").text
        assert client.get(f"/media/{body['file']}").content == FAKE_MP4  # prévisualisation authentifiée
        assert client.get("/oauth/inconnu/start").status_code == 404


def test_publisher_security_upload_and_signed_media(tmp_path, monkeypatch):
    pytest.importorskip("fastapi")
    from fastapi.testclient import TestClient

    cfg = tmp_path / "publisher.yaml"
    cfg.write_text(f"data_dir: {tmp_path / 'pub'}\npoll_seconds: 3600\n"
                   "public_base_url: http://testserver\nmax_upload_mb: 1\n", encoding="utf-8")
    monkeypatch.setenv("VIDEOCAM_PUBLISHER_CONFIG", str(cfg))
    monkeypatch.setenv("VIDEOCAM_TOKEN", "secret")
    from videocam.publisher import server

    auth = {"Authorization": "Bearer secret"}
    meta = json.dumps({"title": "Test"})
    with TestClient(server.app) as client:
        media_dir = server.publisher.media_dir
        # MP4 invalide -> 400 et aucun fichier résiduel
        r = client.post("/api/clips", headers=auth, data={"meta": meta},
                        files={"file": ("bad.mp4", b"not-an-mp4-file-at-all", "video/mp4")})
        assert r.status_code == 400
        assert list(media_dir.iterdir()) == []
        # fichier trop volumineux (> 1 Mo) -> 413 et aucun fichier résiduel
        big = FAKE_MP4 + b"\x00" * (1024 * 1024 + 64)
        r = client.post("/api/clips", headers=auth, data={"meta": meta},
                        files={"file": ("big.mp4", big, "video/mp4")})
        assert r.status_code == 413
        assert list(media_dir.iterdir()) == []
        # URL signée expirée ou falsifiée refusée
        r = client.post("/api/clips", headers=auth, data={"meta": meta},
                        files={"file": ("ok.mp4", FAKE_MP4, "video/mp4")})
        assert r.status_code == 200
        fname = r.json()["file"]
        expired = server.publisher.sign_media_url(fname, ttl_seconds=1)
        server.publisher.clock = lambda: 9e9
        assert client.get(expired).status_code == 403
        assert client.get(f"/media/{fname}?exp=99999999999&sig=bad").status_code == 403


def test_store_token_encryption_and_migration(tmp_path):
    import sqlite3

    from videocam.publisher.store import ENC_PREFIX, Store

    db = tmp_path / "publisher.db"
    # 1. Jetons enregistrés en clair d'abord
    s_plain = Store(db)
    s_plain.save_token("yt", {"refresh_token": "plain-secret"})
    s_plain.conn.close()

    # 2. Ouverture avec clé -> migration transparente vers chiffrement au repos
    s_enc = Store(db, encryption_key="my-master-key")
    assert s_enc.get_token("yt") == {"refresh_token": "plain-secret"}
    s_enc.save_token("tt", {"access_token": "tt-secret"})
    raw_rows = dict(sqlite3.connect(db).execute("SELECT account, data FROM tokens").fetchall())
    assert raw_rows["yt"].startswith(ENC_PREFIX) and "plain-secret" not in raw_rows["yt"]
    assert raw_rows["tt"].startswith(ENC_PREFIX) and "tt-secret" not in raw_rows["tt"]
    assert s_enc.get_token("tt") == {"access_token": "tt-secret"}
    s_enc.conn.close()

    # 3. Ouverture sans clé sur base chiffrée -> erreur explicite
    s_nokey = Store(db)
    with pytest.raises(RuntimeError, match="VIDEOCAM_TOKENS_KEY"):
        s_nokey.get_token("yt")
    s_nokey.conn.close()


def test_pending_review_workflow_and_interactive_dashboard(tmp_path, monkeypatch):
    pytest.importorskip("fastapi")
    from fastapi.testclient import TestClient

    cfg = tmp_path / "publisher.yaml"
    cfg.write_text(
        f"data_dir: {tmp_path / 'pub'}\npoll_seconds: 3600\npublic_base_url: http://testserver\n"
        "require_approval: true\n"
        "accounts:\n"
        "  - name: tt-review\n    platform: tiktok\n    slots: ['12:00']\n    max_per_day: 2\n"
        "  - name: yt-auto\n    platform: youtube\n    require_approval: false\n    slots: ['12:00']\n    max_per_day: 2\n",
        encoding="utf-8",
    )
    monkeypatch.setenv("VIDEOCAM_PUBLISHER_CONFIG", str(cfg))
    monkeypatch.setenv("VIDEOCAM_TOKEN", "secret")
    from videocam.publisher import server

    auth = {"Authorization": "Bearer secret"}
    with TestClient(server.app) as client:
        meta = {"title": "Titre initial", "hook": "Accroche", "description": "Desc", "hashtags": ["tag1"], "score": 88}
        r = client.post("/api/clips", headers=auth, data={"meta": json.dumps(meta)},
                        files={"file": ("clip.mp4", FAKE_MP4, "video/mp4")})
        assert r.status_code == 200
        by_acc = {j["account"]: j for j in r.json()["jobs"]}
        assert by_acc["tt-review"]["status"] == "pending_review"
        assert by_acc["yt-auto"]["status"] == "queued"

        # Le planificateur ne publie pas un job en pending_review
        published: list[tuple[str, int]] = []
        monkeypatch.setattr(server.publisher, "publish",
                            lambda acc, job: published.append((acc.name, job["id"])) or {"id": "p1", "url": "https://x"})
        server.publisher.clock = lambda: _noon()
        started = server.publisher.tick(_noon())
        assert started == [by_acc["yt-auto"]["id"]]
        server.publisher._inflight["yt-auto"].result()
        assert published == [("yt-auto", by_acc["yt-auto"]["id"])]

        # Un clip en pending_review ne doit pas être purgé
        assert server.publisher.store.purgeable_clips(older_than=9e12) == []

        # Connexion session & vérification du dashboard interactif (filtres, lecteur vidéo, boutons, édition)
        client.post("/login", data={"token": "secret", "next": "/dashboard"})
        dash = client.get("/dashboard?status=pending_review&account=tt-review").text
        assert "<video controls" in dash
        assert "Approuver" in dash and "Rejeter" in dash and "Publier" in dash
        assert "Titre initial" in dash

        # Édition rapide des métadonnées via PATCH /api/clips/{clip_id}
        jobs = client.get("/api/jobs?account=tt-review").json()
        clip_id = jobs[0]["clip_id"]
        tt_job_id = jobs[0]["id"]
        r_patch = client.patch(f"/api/clips/{clip_id}", json={
            "title": "Titre édité", "hook": "Nouveau hook", "hashtags": ["#viral", "short"],
        })
        assert r_patch.status_code == 200
        assert r_patch.json()["meta"]["title"] == "Titre édité"
        assert r_patch.json()["meta"]["hashtags"] == ["viral", "short"]

        # Rejeter puis requeue, ou approuver
        assert client.post(f"/api/jobs/{tt_job_id}/reject").status_code == 200
        assert client.get("/api/jobs?status=rejected").json()[0]["id"] == tt_job_id
        assert client.post(f"/api/jobs/{tt_job_id}/retry").status_code == 200
        assert client.get("/api/jobs?status=queued&account=tt-review").json()[0]["id"] == tt_job_id

        # Deuxième clip -> test approve + publish-now
        r2 = client.post("/api/clips", headers=auth, data={"meta": json.dumps({"title": "Clip 2", "accounts": ["tt-review"]})},
                         files={"file": ("clip2.mp4", FAKE_MP4, "video/mp4")})
        j2_id = r2.json()["jobs"][0]["id"]
        assert client.post(f"/api/jobs/{j2_id}/approve").status_code == 200
        assert client.post(f"/api/jobs/{j2_id}/publish-now").status_code == 200
        server.publisher._inflight["tt-review"].result()
        done_ids = [j["id"] for j in client.get("/api/jobs?status=done&account=tt-review").json()]
        assert j2_id in done_ids


def test_analytics_sync_endpoints_and_dashboard(tmp_path, monkeypatch):
    pytest.importorskip("fastapi")
    from fastapi.testclient import TestClient

    cfg = tmp_path / "publisher.yaml"
    cfg.write_text(
        f"data_dir: {tmp_path / 'pub'}\npoll_seconds: 3600\npublic_base_url: http://testserver\n"
        "analytics:\n  enabled: true\n  interval_hours: 6\n  lookback_days: 30\n"
        "accounts:\n"
        "  - name: yt-main\n    platform: youtube\n    slots: ['12:00']\n    max_per_day: 2\n",
        encoding="utf-8",
    )
    monkeypatch.setenv("VIDEOCAM_PUBLISHER_CONFIG", str(cfg))
    monkeypatch.setenv("VIDEOCAM_TOKEN", "secret")
    from videocam.publisher import platforms, server

    auth = {"Authorization": "Bearer secret"}
    with TestClient(server.app) as client:
        # Enregistre 2 clips publiés avec scores différents
        c1 = server.publisher.store.add_clip("a.mp4", {"title": "Top Viral", "score": 92})
        j1 = server.publisher.store.add_job(c1, "yt-main")
        server.publisher.store.finish(j1, {"id": "yt_1", "url": "https://youtube.com/shorts/yt_1"}, 1)

        c2 = server.publisher.store.add_clip("b.mp4", {"title": "Moyen", "score": 72})
        j2 = server.publisher.store.add_job(c2, "yt-main")
        server.publisher.store.finish(j2, {"id": "yt_2", "url": "https://youtube.com/shorts/yt_2"}, 1)

        monkeypatch.setattr(platforms, "fetch_metrics", lambda acc, rids, store, **kw: {
            "yt_1": {"views": 15000, "likes": 1200, "comments": 85},
            "yt_2": {"views": 800, "likes": 40, "comments": 3},
        })

        r_ref = client.post("/api/analytics/refresh", headers=auth)
        assert r_ref.status_code == 200 and r_ref.json() == {"ok": True, "updated": 2}

        r_an = client.get("/api/analytics", headers=auth)
        assert r_an.status_code == 200
        body = r_an.json()
        assert body["summary"]["tracked"] == 2
        assert body["summary"]["views"] == 15800
        assert body["top"][0]["title"] == "Top Viral" and body["top"][0]["views"] == 15000
        buckets = {b["bucket"]: b for b in body["summary"]["by_score"]}
        assert buckets["85+"]["avg_views"] == 15000.0
        assert buckets["70-84"]["avg_views"] == 800.0         # tranches de la grille de notation du prompt

        # Affichage dans le dashboard
        client.post("/login", data={"token": "secret", "next": "/dashboard"})
        dash = client.get("/dashboard").text
        assert "Performances (Analytics)" in dash
        assert "Top Viral" in dash and "15000" in dash


def _publisher(tmp_path, **extra):
    from videocam.config import PublisherConfig
    from videocam.publisher.server import Publisher

    data = {"data_dir": str(tmp_path / "pub"), "timezone": "Europe/Paris", "accounts": [
        {"name": "yt-a", "platform": "youtube", "slots": ["12:00", "18:00"], "max_per_day": 2},
        {"name": "yt-b", "platform": "youtube", "slots": ["12:00"], "max_per_day": 1},
        {"name": "tt", "platform": "tiktok", "slots": ["12:00"], "max_per_day": 1, "languages": ["fr"]},
    ]} | extra
    return Publisher(PublisherConfig.model_validate(data))


def _noon(day=2, hh=12, mm=5):
    from datetime import datetime
    from zoneinfo import ZoneInfo
    return datetime(2026, 12, day, hh, mm, tzinfo=ZoneInfo("Europe/Paris")).timestamp()


def test_routing_one_account_per_platform_and_language(tmp_path):
    pub = _publisher(tmp_path)
    r1 = pub.enqueue("a.mp4", {"title": "A", "score": 80, "language": "fr"})
    assert sorted(j["account"] for j in r1["jobs"]) == ["tt", "yt-a"]
    r2 = pub.enqueue("b.mp4", {"title": "B", "score": 80, "language": "en"})
    # yt-a a déjà 1 clip pour 2/jour (0,5 j), yt-b 0 : le moins chargé reçoit ; tt filtre l'anglais
    assert [j["account"] for j in r2["jobs"]] == ["yt-b"]
    r3 = pub.enqueue("c.mp4", {"title": "C", "accounts": ["yt-b"]})
    assert [j["account"] for j in r3["jobs"]] == ["yt-b"]
    all_pub = _publisher(tmp_path / "all", one_account_per_platform=False)
    assert len(all_pub.enqueue("d.mp4", {"title": "D", "language": "fr"})["jobs"]) == 3


def test_tick_publishes_best_clip_and_pauses_account_on_quota(tmp_path, monkeypatch):
    from videocam.publisher.platforms import AccountError

    pub = _publisher(tmp_path, accounts=[{"name": "yt-a", "platform": "youtube", "slots": ["12:00", "18:00"],
                                          "max_per_day": 2}])
    pub.enqueue("low.mp4", {"title": "Faible", "score": 60, "clip_key": "v:1"})
    pub.enqueue("high.mp4", {"title": "Fort", "score": 95, "clip_key": "v:2"})
    published = []
    monkeypatch.setattr(pub, "publish", lambda acc, job: published.append(job["file"]) or {"id": "x", "url": "u"})
    pub.clock = lambda: _noon()

    assert pub.tick(_noon(hh=11)) == []                    # pas encore l'heure
    assert len(pub.tick(_noon())) == 1
    pub._inflight["yt-a"].result()
    assert published == ["high.mp4"]                        # le meilleur score passe devant
    assert pub.tick(_noon(mm=30)) == []                     # créneau de 12:00 déjà consommé

    def quota(acc, job):
        raise AccountError("quota YouTube épuisé", pause_s=3600)
    monkeypatch.setattr(pub, "publish", quota)
    pub.clock = lambda: _noon(hh=18)
    assert len(pub.tick(_noon(hh=18))) == 1
    pub._inflight["yt-a"].result()
    jobs = {j["title"]: j for j in pub.store.list_jobs()}
    assert jobs["Faible"]["status"] == "queued" and jobs["Faible"]["attempts"] == 0  # le clip n'est pas pénalisé
    st = next(a for a in pub.status()["accounts"] if a["name"] == "yt-a")
    assert st["paused_until"] and "quota" in st["last_error"]
    assert pub.tick(_noon(hh=18, mm=10)) == []              # compte en pause


def test_old_clips_expire(tmp_path, monkeypatch):
    pub = _publisher(tmp_path, accounts=[{"name": "tt", "platform": "tiktok", "slots": ["12:00"],
                                          "max_age_days": 1}])
    pub.enqueue("old.mp4", {"title": "Vieux", "score": 99})
    monkeypatch.setattr(pub, "publish", lambda acc, job: {"id": "x"})
    assert pub.tick(_noon() + 3 * 86400 + 10**9) == []
    assert pub.store.list_jobs()[0]["status"] == "expired"


def test_store_migrates_v1_schema(tmp_path):
    import sqlite3

    from videocam.publisher.store import Store

    db = tmp_path / "publisher.db"
    conn = sqlite3.connect(db)
    conn.executescript("""
        CREATE TABLE clips (id INTEGER PRIMARY KEY AUTOINCREMENT, file TEXT NOT NULL, meta TEXT NOT NULL,
                            created_at REAL NOT NULL, purged INTEGER NOT NULL DEFAULT 0);
        CREATE TABLE jobs (id INTEGER PRIMARY KEY AUTOINCREMENT, clip_id INTEGER NOT NULL, platform TEXT NOT NULL,
                           scheduled_at REAL NOT NULL, status TEXT NOT NULL, attempts INTEGER NOT NULL DEFAULT 0,
                           next_try_at REAL, result TEXT, error TEXT, updated_at REAL NOT NULL);
        CREATE INDEX idx_jobs_due ON jobs(status, scheduled_at);
        CREATE TABLE tokens (platform TEXT PRIMARY KEY, data TEXT NOT NULL, updated_at REAL NOT NULL);
        INSERT INTO clips(file, meta, created_at) VALUES ('a.mp4', '{"title": "A", "score": 77}', 1);
        INSERT INTO jobs(clip_id, platform, scheduled_at, status, updated_at) VALUES (1, 'tiktok', 5, 'queued', 1);
        INSERT INTO jobs(clip_id, platform, scheduled_at, status, updated_at) VALUES (1, 'youtube', 5, 'done', 2);
        INSERT INTO tokens VALUES ('tiktok', '{"access_token": "t"}', 1);
    """)
    conn.commit()
    conn.close()
    store = Store(db)
    jobs = {j["account"]: j for j in store.list_jobs()}
    assert jobs["tiktok"]["status"] == "queued" and jobs["youtube"]["published_at"] == 2
    assert jobs["tiktok"]["score"] == 77
    assert store.get_token("tiktok") == {"access_token": "t"}
