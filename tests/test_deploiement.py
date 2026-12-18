"""Déploiement : videocam upgrade (retour arrière), workflow GitHub, scripts d'installation, image Docker."""

import subprocess
from pathlib import Path

import pytest
import yaml

from videocam.upgrade import UpgradeError, upgrade

ROOT = Path(__file__).resolve().parent.parent


class Git:
    """Faux git/pip/systemctl : HEAD passe de a1 à b2 après le pull."""

    def __init__(self, dirty="", import_ok=True, git_repo=True, moves=True):
        self.calls, self.head = [], "a1" * 20
        self.dirty, self.import_ok, self.git_repo, self.moves = dirty, import_ok, git_repo, moves

    def __call__(self, cmd, timeout=900):
        self.calls.append(cmd)
        ok = subprocess.CompletedProcess(cmd, 0, "", "")
        if cmd[0] == "git":
            sub = cmd[3]
            if sub == "rev-parse":
                return subprocess.CompletedProcess(cmd, 0 if self.git_repo else 128, self.head + "\n",
                                                   "" if self.git_repo else "not a git repository")
            if sub == "status":
                return subprocess.CompletedProcess(cmd, 0, self.dirty, "")
            if sub in ("pull", "checkout") and self.moves:
                self.head = cmd[-1] if sub == "checkout" and len(cmd[-1]) == 40 else "b2" * 20
            return ok
        if cmd[1:3] == ["-c", "import videocam.pipeline"] or cmd[1:3] == ["-c", "import videocam.publisher.server"]:
            if not self.import_ok:
                self.import_ok = True  # l'ancienne version se recharge bien
                return subprocess.CompletedProcess(cmd, 1, "", "ImportError: boom")
        return ok


def test_upgrade_updates_installs_checks_and_restarts(tmp_path):
    git = Git()
    res = upgrade(tmp_path, "worker", run=git)
    assert res == {"action": "updated", "previous": "a1" * 20, "current": "b2" * 20, "restarted": True}
    subs = [c[3] if c[0] == "git" else c[-1] for c in git.calls]
    assert subs[:4] == ["rev-parse", "status", "fetch", "pull"]
    assert any(c[-1] == f"{tmp_path}[worker]" for c in git.calls)
    assert git.calls[-1] == ["systemctl", "--user", "restart", "videocam-worker"]


def test_upgrade_rolls_back_when_the_new_version_does_not_load(tmp_path):
    git = Git(import_ok=False)
    res = upgrade(tmp_path, "publisher", run=git, restart=False)
    assert res["action"] == "rolled_back" and res["rejected"] == "b2" * 20 and "ImportError" in res["detail"]
    assert ["git", "-C", str(tmp_path), "checkout", "--quiet", "a1" * 20] in git.calls
    assert not any(c[0] == "systemctl" for c in git.calls)


def test_upgrade_refuses_unsafe_situations(tmp_path):
    with pytest.raises(UpgradeError, match="clone git"):
        upgrade(tmp_path, run=Git(git_repo=False))
    with pytest.raises(UpgradeError, match="modifiés"):
        upgrade(tmp_path, run=Git(dirty=" M src/videocam/cli.py\n"))
    with pytest.raises(UpgradeError, match="référence"):
        upgrade(tmp_path, ref="main; rm -rf /", run=Git())
    with pytest.raises(UpgradeError, match="rôle"):
        upgrade(tmp_path, role="vps", run=Git())
    assert upgrade(tmp_path, run=Git(moves=False))["action"] == "none"
    git = Git()
    upgrade(tmp_path, ref="v1.2.0", run=git, restart=False)
    assert ["git", "-C", str(tmp_path), "checkout", "--quiet", "v1.2.0"] in git.calls


def test_upgrade_command_reports_the_result(monkeypatch, tmp_path):
    from typer.testing import CliRunner

    from videocam import upgrade as upgrade_mod
    from videocam.cli import app

    monkeypatch.setattr(upgrade_mod, "upgrade", lambda root, role, ref, restart: {
        "action": "updated", "previous": "a" * 40, "current": "b" * 40, "restarted": False})
    res = CliRunner().invoke(app, ["upgrade", "--root", str(tmp_path), "--no-restart"])
    assert res.exit_code == 0 and "aaaaaaaa -> bbbbbbbb" in res.output and "Redémarre" in res.output


def test_deploy_workflow_is_manual_tested_and_secret_free():
    text = (ROOT / ".github/workflows/deploy.yml").read_text(encoding="utf-8")
    wf = yaml.safe_load(text)
    triggers = wf.get("on") or wf.get(True)                              # PyYAML lit « on » comme True
    assert set(triggers) == {"workflow_dispatch", "release"}             # jamais sur un simple push
    assert wf["jobs"]["deploy"]["needs"] == "test" and wf["permissions"] == {"contents": "read"}
    for name in ("VPS_HOST", "VPS_USER", "VPS_SSH_KEY", "VPS_KNOWN_HOSTS"):
        assert f"secrets.{name}" in text
    assert "StrictHostKeyChecking=no" not in text and "BEGIN" not in text
    assert "update-vps.sh" in text


def test_install_scripts_and_docker_image():
    for script in ("install-worker.sh", "update-vps.sh", "install-vps.sh"):
        assert subprocess.run(["bash", "-n", str(ROOT / "deploy" / script)]).returncode == 0
    worker = (ROOT / "deploy/install-worker.sh").read_text(encoding="utf-8")
    assert "videocam pair" in worker and "systemctl --user enable --now videocam-worker" in worker
    update = (ROOT / "deploy/update-vps.sh").read_text(encoding="utf-8")
    assert "retour à la version précédente" in update and "--exclude publisher-data" in update
    docker = (ROOT / "deploy/Dockerfile.worker").read_text(encoding="utf-8")
    assert "ARG BASE=nvidia/cuda:" in docker and "cudnn-runtime" in docker
    assert "NVIDIA_DRIVER_CAPABILITIES=compute,video,utility" in docker and '"/app[worker]"' in docker
    assert "--build-arg BASE=ubuntu:24.04" in docker                     # mode CPU documenté
    compose = yaml.safe_load((ROOT / "deploy/docker-compose.worker.yml").read_text(encoding="utf-8"))
    assert compose["services"]["worker-cpu"]["build"]["args"]["BASE"] == "ubuntu:24.04"
