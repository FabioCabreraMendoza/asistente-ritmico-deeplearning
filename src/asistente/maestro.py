"""MAESTRO v3 (MIDI) como segunda fuente de interpretaciones humanas reales (adultos, pianistas de concurso).

Igual que `pianovam_midi`: las notas son reales y los detectores, simulados con el perfil `pianovam`
(calibrado con notas reales, D7). Se usan los splits oficiales de MAESTRO (train / validation / test).
NO se usa el audio: la CRNN de ByteDance se entrenó con MAESTRO, así que su audio no sirve para evaluar la
rama de audio (la red ya lo "vio"). Licencia: CC BY-NC-SA 4.0 (uso no comercial). Descarga:
https://storage.googleapis.com/magentadata/datasets/maestro/v3.0.0/maestro-v3.0.0-midi.zip (~56 MB),
descomprimido en datos/maestro/.
"""

from __future__ import annotations

import csv
from pathlib import Path

import numpy as np

from .config import Config
from .sintetico import PERFILES, audio_calibrado, desplazar, video_calibrado

SPLIT_MAESTRO = {"train": "train", "valid": "validation", "test": "test"}


def leer_metadatos(dir_maestro: str | Path) -> list:
    ruta = Path(dir_maestro) / "maestro-v3.0.0.csv"
    if not ruta.exists():
        raise FileNotFoundError(f"No está {ruta}: descargar y descomprimir maestro-v3.0.0-midi.zip en datos/maestro/")
    with open(ruta, encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def grabaciones_maestro_midi(cfg: Config, n: dict) -> dict:
    from .pianovam import _recortar, notas_desde_midi

    d, pf = cfg.datos, PERFILES["pianovam"]
    filas = leer_metadatos(d.dir_maestro)
    out = {}
    for j, (split, k) in enumerate(n.items()):
        rng = np.random.default_rng([d.semilla_datos, 20 + j])
        candidatas = [f for f in filas if f["split"] == SPLIT_MAESTRO[split]]
        out[split] = []
        for i in rng.permutation(len(candidatas))[:k]:
            f = candidatas[i]
            notas = _recortar(notas_desde_midi(Path(d.dir_maestro) / f["midi_filename"]), d.max_dur_s)
            T = int(np.ceil((notas[:, 2].max() + 1.0) / d.paso_s))
            V, A = video_calibrado(notas, T, d.paso_s, rng, pf), audio_calibrado(notas, T, d.paso_s, rng, pf)
            if split != "train":
                V = desplazar(V, int(round(d.desfase_av_ms_eval / 1000.0 / d.paso_s)))
            out[split].append(
                dict(
                    id=f["midi_filename"],
                    tocadas=notas,
                    V=V,
                    A=A,
                    T=T,
                    bpm=None,
                    perfil="maestro",
                    obra=f"{f['canonical_composer']} - {f['canonical_title']}",
                )
            )
    return out
