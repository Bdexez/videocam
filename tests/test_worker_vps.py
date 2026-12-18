"""PC de rendu et VPS : appairage, jeton dédié, battement de cœur, config centrale, prévision de stock."""

import json
import time

import pytest

pytest.importorskip("fastapi")

from videocam.config import PublisherConfig, WorkerConfig, merge_central_config, strip_local_keys  # noqa: E402
from videocam.publisher.scheduling import stock_forecast  # noqa: E402
from videocam.publisher.server import Publisher  # noqa: E402

FAKE_MP4 = b"\x00\x00\x00\x18ftypmp42\x00\x00\x00\x00mp42isom"
CHANNEL = "sources:\n  channels:\n    - url: https://www.youtube.com/@moi\n      rights: own\n"


@pytest.fixture
def server_app(tmp_path, monkeypatch):
    cfg = tmp_path / "publisher.yaml"
    cfg.write_text(f"data_dir: {tmp_path / 'pub'}\npoll_seconds: 3600\npublic_base_url: https://vps.test\n"
                   "accounts:\n  - name: tt\n    platform: tiktok\n", encoding="utf-8")
    monkeypatch.setenv("VIDEOCAM_PUBLISHER_CONFIG", str(cfg))
    monkeypatch.setenv("VIDEOCAM_TOKEN", "secret")
    from videocam.publisher import server
    return server


ADMIN = {"Authorization": "Bearer secret"}


def _pair(client, name="pc-salon"):
    code = client.post("/api/worker/pairing-code", headers=ADMIN).json()
    assert code["command"] == f"videocam pair https://vps.test {code['code']}"
    return client.post("/api/worker/pair", json={"code": code["code"], "name": name}).json()


def test_pairing_gives_a_dedicated_token_with_limited_rights(server_app):
    from fastapi.testclient import TestClient

    with TestClient(server_app.app) as client:
        pub = server_app.publisher
        code = client.post("/api/worker/pairing-code", headers=ADMIN).json()["code"]
        assert client.post("/api/worker/pairing-code").status_code == 401
        assert client.post("/api/worker/pair", json={"code": "AAAA-BBBB"}).status_code == 401
        res = client.post("/api/worker/pair", json={"code": code.lower().replace("-", " "), "name": "pc/salon"})
        assert res.status_code == 200, res.text
        token = res.json()["token"]
        assert token.startswith("vcw_") and res.json()["name"] == "pcsalon"
        assert client.post("/api/worker/pair", json={"code": code}).status_code == 401  # usage unique
        assert token not in json.dumps(pub.store.workers())                         # seul le haché est gardé

        pc = {"Authorization": f"Bearer {token}"}
        assert client.get("/api/status", headers=pc).status_code == 200
        r = client.post("/api/clips", headers=pc, data={"meta": json.dumps({"title": "c", "score": 50})},
                        files={"file": ("c.mp4", FAKE_MP4, "video/mp4")})
        assert r.status_code == 200, r.text
        assert client.post("/api/accounts", headers=pc, json={"name": "x1", "platform": "tiktok"}).status_code == 401
        assert client.put("/api/worker/config", headers=pc, json={"yaml": CHANNEL}).status_code == 401
        assert client.get("/api/status", headers=ADMIN).status_code == 200            # VIDEOCAM_TOKEN toujours accepté

        old = client.post("/api/worker/pairing-code", headers=ADMIN).json()["code"]
        pub.clock = lambda: time.time() + 16 * 60
        assert client.post("/api/worker/pair", json={"code": old}).status_code == 401  # expiré
        pub.clock = time.time

        worker_id = pub.store.workers()[0]["id"]
        assert client.post(f"/api/workers/{worker_id}/revoke", headers=ADMIN).status_code == 200
        assert client.get("/api/status", headers=pc).status_code == 401

        for _ in range(6):
            r = client.post("/api/worker/pair", json={"code": "ZZZZ-ZZZZ"})
        assert r.status_code == 429                                                  # essais limités par IP


def test_heartbeat_dashboard_and_offline_alert(server_app):
    from fastapi.testclient import TestClient

    with TestClient(server_app.app, base_url="https://testserver") as client:  # cookie de session Secure
        pub = server_app.publisher
        pc = {"Authorization": f"Bearer {_pair(client)['token']}"}
        r = client.post("/api/worker/heartbeat", headers=pc,
                        json={"name": "pc-salon", "state": "processing", "video": "Ma vidéo", "version": "0.1.0"})
        assert r.status_code == 200 and r.json()["config_version"] is None
        w = client.get("/api/status", headers=pc).json()["workers"][0]
        assert w["online"] and w["heartbeat"]["video"] == "Ma vidéo"
        client.post("/login", data={"token": "secret", "next": "/dashboard"})
        assert "traite « Ma vidéo »" in client.get("/dashboard").text
        assert "Appairer un PC" in client.get("/dashboard/worker").text

        sent = []
        pub.notifier.send = lambda event, title, msg, **kw: sent.append((event, kw["key"])) or True
        assert pub.check_workers() == []
        pub.clock = lambda: time.time() + 31 * 60
        assert pub.check_workers() == [w["id"]]
        assert sent[0][0] == "worker_offline"
        pub.check_workers()
        assert sent[0][1] == sent[1][1]               # même absence : même clé, le délai anti-répétition s'applique
        pub.clock = time.time

        r = client.post("/api/worker/heartbeat", headers=ADMIN, json={"name": "Vieux PC", "state": "idle"})
        assert r.json()["worker_id"] == "legacy-vieux-pc"                            # PC sur l'ancien jeton partagé
        client.cookies.clear()
        assert client.post("/api/worker/heartbeat", json={"name": "x"}).status_code == 401


def test_central_config_is_validated_seeded_once_and_served(server_app):
    from fastapi.testclient import TestClient

    with TestClient(server_app.app) as client:
        pc = {"Authorization": f"Bearer {_pair(client)['token']}"}
        assert client.get("/api/worker/config", headers=pc).json() == {"yaml": "", "version": None, "updated_at": None}
        bad = "sources:\n  channels:\n    - url: https://www.youtube.com/@x\n"
        r = client.put("/api/worker/config", headers=ADMIN, json={"yaml": bad})
        assert r.status_code == 400 and "rights" in r.json()["detail"]
        assert client.post("/api/worker/config/seed", headers=pc, json={"yaml": CHANNEL}).json()["seeded"]
        assert not client.post("/api/worker/config/seed", headers=pc,
                               json={"yaml": "highlights:\n  max_clips: 9\n"}).json()["seeded"]
        first = client.get("/api/worker/config", headers=pc).json()
        r = client.put("/api/worker/config", headers=ADMIN, json={"yaml": CHANNEL + "highlights:\n  max_clips: 6\n"})
        assert r.status_code == 200 and r.json()["version"] != first["version"]
        hb = client.post("/api/worker/heartbeat", headers=pc, json={"name": "pc"}).json()
        assert hb["config_version"] == r.json()["version"]


def test_merge_keeps_machine_settings_local():
    local = {"workdir": "/data", "transcribe": {"device": "cuda", "model": "small"},
             "shipper": {"vps_url": "https://a"}, "highlights": {"max_clips": 3}}
    central = {"workdir": "/ailleurs", "transcribe": {"device": "cpu", "model": "large-v3"},
               "shipper": {"vps_url": "https://b", "accounts": ["tt"]}, "highlights": {"model": "x"}}
    merged = merge_central_config(local, central)
    assert merged["workdir"] == "/data" and merged["transcribe"] == {"device": "cuda", "model": "large-v3"}
    assert merged["shipper"] == {"vps_url": "https://a", "accounts": ["tt"]}
    assert merged["highlights"] == {"max_clips": 3, "model": "x"}
    assert "workdir" not in strip_local_keys(local) and "vps_url" not in strip_local_keys(local)["shipper"]


class FakeShipper:
    def __init__(self, cfg):
        self.cfg = cfg
        self.central = {"yaml": "", "version": None}
        self.seeded: list[str] = []

    def central_config(self):
        return self.central

    def seed_config(self, text):
        self.seeded.append(text)
        return True

    def heartbeat(self, state):
        self.last_state = state
        return {"ok": True, "config_version": self.central["version"]}


def test_pipeline_seeds_then_applies_the_central_config(tmp_path, monkeypatch):
    import yaml

    from videocam.pipeline import Pipeline

    monkeypatch.setenv("VIDEOCAM_WORKER_TOKEN", "vcw_x")
    local = WorkerConfig.model_validate({"workdir": str(tmp_path / "w"), "transcribe": {"device": "cpu"},
                                         "highlights": {"max_clips": 3}, "shipper": {"vps_url": "https://vps.test"}})
    pipe = Pipeline(local)
    fake = FakeShipper(local.shipper)
    pipe.shipper = fake

    assert not pipe.apply_central_config()                  # le VPS n'a rien : on lui propose la config locale
    seed = yaml.safe_load(fake.seeded[0])
    assert seed["highlights"] == {"max_clips": 3} and "workdir" not in seed and "device" not in seed["transcribe"]

    fake.central = {"yaml": CHANNEL + "highlights:\n  max_clips: 7\ntranscribe:\n  device: cuda\n", "version": "v1"}
    assert pipe.send_heartbeat()["config_version"] == "v1"  # le battement de cœur signale la nouvelle version
    assert fake.last_state["state"] == "idle" and fake.last_state["config_version"] is None
    assert pipe.apply_central_config()
    assert pipe.cfg.highlights.max_clips == 7 and pipe.cfg.sources.channels[0].rights == "own"
    assert pipe.cfg.transcribe.device == "cpu" and pipe.config_version == "v1"  # GPU : réglage du PC conservé
    assert not pipe.apply_central_config()                  # rien de nouveau

    fake.central = {"yaml": "highlights:\n  max_clips: -4\n", "version": "v2"}
    pipe.send_heartbeat()
    assert not pipe.apply_central_config()
    assert pipe.cfg.highlights.max_clips == 7 and "config centrale ignorée" in pipe.config_error


def test_cli_pair_writes_the_worker_token(tmp_path, monkeypatch):
    from typer.testing import CliRunner

    from videocam import shipper
    from videocam.cli import app
    from videocam.onboarding import read_env

    calls = []
    monkeypatch.setattr(shipper, "pair", lambda url, code, name: calls.append((url, code, name)) or
                        {"token": "vcw_abc", "name": name, "worker_id": "1"})
    env = tmp_path / ".env"
    env.write_text("ANTHROPIC_API_KEY=k\n", encoding="utf-8")
    res = CliRunner().invoke(app, ["pair", "https://vps.test/", "ABCD-EFGH", "--name", "pc", "--env-file", str(env)])
    assert res.exit_code == 0, res.output
    assert calls == [("https://vps.test", "ABCD-EFGH", "pc")]
    assert read_env(env) == {"ANTHROPIC_API_KEY": "k", "VIDEOCAM_WORKER_TOKEN": "vcw_abc",
                             "VIDEOCAM_VPS_URL": "https://vps.test"}
    res = CliRunner().invoke(app, ["pair", "http://vps.test", "ABCD-EFGH", "--env-file", str(env)])
    assert res.exit_code == 1 and "https://" in res.output


def test_stock_forecast_and_low_stock_alert(tmp_path):
    assert stock_forecast(6, 3, 3.0, 0)["dry_at"] is None                          # les arrivées suivent
    fc = stock_forecast(4, 4, 2.0, 1000.0)
    assert fc["days_left"] == 1.0 and fc["dry_at"] == 1000.0 + 2 * 86400

    pub = Publisher(PublisherConfig.model_validate({
        "data_dir": str(tmp_path / "pub"), "accounts": [{"name": "tt", "platform": "tiktok", "max_per_day": 4}]}))
    pub.store.save_token("tt", {"access_token": "t"})
    for i in range(2):
        pub.enqueue(f"c{i}.mp4", {"title": f"c{i}", "score": 50})
    fc = next(a for a in pub.status()["accounts"] if a["name"] == "tt")["forecast"]
    assert fc["stock"] == 2 and fc["days_left"] == 0.5 and fc["inflow_per_day"] == 2.0 and fc["dry_at"]
    sent = []
    pub.notifier.send = lambda event, title, msg, **kw: sent.append((event, msg)) or True
    assert pub.check_low_stock() == ["tt"]
    assert sent[0][0] == "low_stock" and "hors ligne" in sent[0][1]
