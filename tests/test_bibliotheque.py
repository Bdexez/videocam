"""Bibliothèque de clips du VPS : redistribution vers les comptes et conservation (jours, Go)."""

import time
from datetime import datetime
from zoneinfo import ZoneInfo

import pytest

pytest.importorskip("fastapi")

from videocam.config import PublisherConfig  # noqa: E402
from videocam.publisher.scheduling import niche_matches  # noqa: E402
from videocam.publisher.server import Publisher  # noqa: E402


def _pub(tmp_path, accounts, **extra) -> Publisher:
    return Publisher(PublisherConfig.model_validate({
        "data_dir": str(tmp_path / "pub"), "timezone": "Europe/Paris", "accounts": accounts,
        "analytics": {"enabled": False}} | extra))


def _noon(hh=12, mm=5) -> float:
    return datetime(2026, 12, 2, hh, mm, tzinfo=ZoneInfo("Europe/Paris")).timestamp()


def _clip(pub, name, size=1000, **meta) -> int:
    (pub.media_dir / name).write_bytes(b"x" * size)
    pub.enqueue(name, {"title": name, "score": 50, "clip_key": name} | meta)
    return pub.store.clip_by_key(name)["id"]


def _jobs(pub, account):
    return sorted(j["title"] for j in pub.store.list_jobs(account=account))


def test_new_account_has_a_clip_ready_at_its_first_slot(tmp_path, monkeypatch):
    pub = _pub(tmp_path, [{"name": "tt", "platform": "tiktok", "slots": ["12:00"], "max_per_day": 1}])
    pub.clock = lambda: _noon()
    for name, score, lang in [("a", 60, "fr"), ("b", 90, "fr"), ("c", 70, "fr"), ("d", 99, "en")]:
        _clip(pub, name, score=score, language=lang)
    assert _jobs(pub, "tt") == ["a", "b", "c", "d"]

    pub.create_account("yt-new", "youtube")
    pub.update_account("yt-new", {"enabled": True, "slots": ["12:00"], "max_per_day": 1, "languages": ["fr"]})
    assert _jobs(pub, "yt-new") == ["a", "b", "c"]          # stock_days 3 × 1/jour, clips en anglais exclus
    published = []
    monkeypatch.setattr(pub, "publish", lambda acc, job: published.append((acc.name, job["file"])) or {"id": "x"})
    pub.tick(_noon())
    for fut in list(pub._inflight.values()):
        fut.result(5)
    assert ("yt-new", "b") in published                     # meilleur clip au premier créneau
    assert pub.redistribute(_noon()) == {}                  # idempotent : rien de reproposé


def test_redistribution_respects_platform_niche_age_target_and_rejections(tmp_path):
    accounts = [{"name": "yt-a", "platform": "youtube", "max_per_day": 1, "niche": "science, espace"},
                {"name": "tt", "platform": "tiktok", "max_per_day": 1}]
    pub = _pub(tmp_path, accounts, library={"stock_days": 10})
    pub.clock = lambda: time.time()
    _clip(pub, "deja-yt", niche="Espace")                   # routé sur yt-a ET tt à la réception
    _clip(pub, "sport", niche="sport")                      # niche hors de yt-a
    old = _clip(pub, "vieux", niche="science")
    pub.store.conn.execute("UPDATE clips SET created_at=? WHERE id=?", (time.time() - 40 * 86400, old))
    _clip(pub, "cible-tt", niche="science", accounts=["tt"])  # le PC l'a destiné à tt seulement
    refused = _clip(pub, "refuse", niche="science")
    pub.store.conn.execute("UPDATE jobs SET status='rejected' WHERE clip_id=?", (refused,))
    _clip(pub, "absent", niche="science")
    (pub.media_dir / "absent").unlink()
    pub.store.conn.commit()

    pub.create_account("yt-b", "youtube")
    pub.update_account("yt-b", {"enabled": True, "max_per_day": 1, "niche": "SCIENCE"})
    # deja-yt : déjà sur yt-a (un compte par plateforme) ; sport : autre niche ; vieux : trop ancien ;
    # cible-tt : cible du PC ; refuse : refusé à la validation ; absent : fichier disparu -> rien à proposer
    assert _jobs(pub, "yt-b") == []

    _clip(pub, "nouveau-tt", niche="science", accounts=["tiktok"])
    pub.cfg.one_account_per_platform = False
    pub.update_account("yt-b", {"niche": ""})                # sans niche : tout ce qui reste éligible
    assert _jobs(pub, "yt-b") == ["deja-yt", "sport"]
    assert len(_jobs(pub, "tt")) == 7                       # tt a tout reçu à la réception, rien ne lui est retiré


def test_redistribution_stops_at_the_target_stock_and_uses_approval(tmp_path):
    pub = _pub(tmp_path, [{"name": "tt", "platform": "tiktok", "max_per_day": 1}], library={"stock_days": 2},
               require_approval=True)
    pub.clock = lambda: time.time()
    for i in range(5):
        _clip(pub, f"c{i}", score=10 * i)
    pub.create_account("ig", "instagram")
    pub.update_account("ig", {"enabled": True, "max_per_day": 1})
    jobs = pub.store.list_jobs(account="ig")
    assert sorted(j["title"] for j in jobs) == ["c3", "c4"]             # 2 jours × 1/jour, les mieux notés
    assert {j["status"] for j in jobs} == {"pending_review"}          # validation demandée respectée
    pub.update_account("ig", {"max_per_day": 2})
    assert len(pub.store.list_jobs(account="ig")) == 4


def test_library_retention_days_then_size_cap(tmp_path):
    pub = _pub(tmp_path, [{"name": "tt", "platform": "tiktok", "max_per_day": 5}],
               library={"retention_days": 10, "max_gb": 2500 / 1024 ** 3, "redistribute": False})
    ids = {n: _clip(pub, n, score=s) for n, s in
           [("vieux", 99), ("faible", 10), ("fort", 90), ("en-file", 5), ("envoi", 1), ("a-valider", 1)]}
    now = time.time()
    conn = pub.store.conn
    conn.execute("UPDATE clips SET created_at=? WHERE id=?", (now - 20 * 86400, ids["vieux"]))
    for name in ("vieux", "faible", "fort"):
        conn.execute("UPDATE jobs SET status='done' WHERE clip_id=?", (ids[name],))
    conn.execute("UPDATE jobs SET status='running' WHERE clip_id=?", (ids["envoi"],))
    conn.execute("UPDATE jobs SET status='pending_review' WHERE clip_id=?", (ids["a-valider"],))
    conn.commit()
    assert pub.status()["library"]["clips"] == 6 and pub.status()["library"]["bytes"] == 6000

    purged = pub.purge_media(now)
    # vieux : conservation dépassée ; puis plafond 2500 o : faible, fort, et en dernier le clip en file
    assert purged == [ids["vieux"], ids["faible"], ids["fort"], ids["en-file"]]
    assert sorted(p.name for p in pub.media_dir.iterdir()) == ["a-valider", "envoi"]
    queued = next(j for j in pub.store.list_jobs() if j["title"] == "en-file")
    assert queued["status"] == "cancelled" and queued["error"] == "bibliothèque pleine"
    assert pub.status()["library"] == {"clips": 2, "bytes": 2000, "max_bytes": 2500, "retention_days": 10}


def test_recent_clips_stay_in_the_library_after_publication(tmp_path):
    pub = _pub(tmp_path, [{"name": "tt", "platform": "tiktok"}])
    cid = _clip(pub, "publie")
    pub.store.conn.execute("UPDATE jobs SET status='done' WHERE clip_id=?", (cid,))
    pub.store.conn.commit()
    assert pub.purge_media(time.time() + 5 * 86400) == []   # gardé pour les comptes ajoutés plus tard
    assert (pub.media_dir / "publie").exists()


def test_niche_matching_rules():
    assert niche_matches("", "sport") and niche_matches(None, None)
    assert niche_matches("Science, Espace", "espace") and niche_matches("cuisine", "Cuisine ; desserts")
    assert niche_matches("télé", "tele")
    assert not niche_matches("science", None) and not niche_matches("science", "sport")
