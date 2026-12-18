"""Banque de musiques libres de droits : choix d'une piste selon l'humeur du clip, crédit si la licence l'exige.

Le dossier contient les fichiers audio et un `bank.yaml` :

    tracks:
      - file: calme-01.mp3
        moods: [inspiring, emotional]
        license: cc0              # obligatoire : cc0 | cc_by | royalty_free | own
      - file: rythme-02.mp3
        moods: [funny, surprising]
        license: cc_by
        attribution: "Artiste — Titre (CC BY 4.0)"   # obligatoire pour cc_by

Une piste sans licence déclarée, ou en cc_by sans crédit, est refusée au chargement.
"""

from __future__ import annotations

import hashlib
import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, Field, model_validator

log = logging.getLogger(__name__)

MusicLicense = Literal["cc0", "cc_by", "royalty_free", "own"]


class Track(BaseModel):
    file: str
    moods: list[str] = Field(default_factory=list)
    license: MusicLicense
    attribution: str = ""

    @model_validator(mode="before")
    @classmethod
    def _license_declared(cls, data):
        if isinstance(data, dict) and not data.get("license"):
            raise ValueError(f"piste {data.get('file') or '?'} : champ `license` obligatoire "
                             "(cc0, cc_by, royalty_free ou own)")
        return data

    @model_validator(mode="after")
    def _attribution(self) -> "Track":
        if self.license == "cc_by" and not self.attribution.strip():
            raise ValueError(f"piste {self.file} : licence cc_by, `attribution` (crédit à afficher) obligatoire")
        return self


@dataclass
class MusicBank:
    root: Path
    tracks: list[Track] = field(default_factory=list)

    @classmethod
    def load(cls, root: str | Path) -> "MusicBank":
        root = Path(root).expanduser()
        manifest = root / "bank.yaml"
        if not manifest.is_file():
            raise FileNotFoundError(f"banque de musique : {manifest} introuvable")
        data = yaml.safe_load(manifest.read_text(encoding="utf-8")) or {}
        tracks = []
        for raw in data.get("tracks") or []:
            track = Track.model_validate(raw)
            if not (root / track.file).is_file():
                log.warning("banque de musique : %s absent, piste ignorée", track.file)
                continue
            tracks.append(track)
        return cls(root, tracks)

    def pick(self, mood: str | None, seed: str) -> Track | None:
        """Piste de l'humeur demandée (toutes si aucune ne correspond), choisie de façon stable par `seed`
        (clip et compte) : deux comptes n'ont pas forcément la même musique sur le même clip."""
        if not self.tracks:
            return None
        pool = [t for t in self.tracks if mood and mood in t.moods] or self.tracks
        digest = int(hashlib.sha256(seed.encode("utf-8")).hexdigest(), 16)
        return pool[digest % len(pool)]

    def path(self, track: Track) -> Path:
        return self.root / track.file

    @staticmethod
    def credit(track: Track) -> str:
        return track.attribution.strip() if track.license == "cc_by" else ""
