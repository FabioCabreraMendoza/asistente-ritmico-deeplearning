"""Partituras reales de ejercicios para principiantes (Mutopia Project) como ejercicios en modo metrónomo.

Reemplaza al generador de melodías al azar (`sintetico.generar_ejercicio`) por obras pedagógicas reales:
Burgmüller Op. 100, Czerny Op. 821/840, Schumann Op. 68, Cuaderno de Anna Magdalena Bach, sonatinas de
Clementi Op. 36 y Kuhlau Op. 20 (`scripts/descargar_partituras.py`). La PARTITURA es real; el estudiante,
sus errores y los detectores siguen simulados (`simular_interpretacion` + perfil), igual que en D5.

Decisiones (ver D8 en docs/EXPERIMENTOS.md):
- Tempo de práctica: el BPM se sortea del perfil (niño: 50-80 por negra), no el de la obra (muchas están
  a 110-160): en clase se practica lento con metrónomo.
- La unidad del pulso es la del denominador de la cifra de compás (6/8 -> 6 corcheas por compás); así el
  reporte dice "tiempo 4" contando como se cuenta en clase.
- Cada obra se corta en tramos de ~dur_s que empiezan en una barra de compás (el metrónomo marca 0 s
  al inicio de cada tramo). Con anacrusa, las barras quedan corridas: limitación conocida.
- Separación por OBRA (no por tramo) entre train, valid y test: un tramo de valid nunca comparte obra con
  uno de train.
"""

from __future__ import annotations

import csv
import warnings
from pathlib import Path

import numpy as np

from .constantes import LA0, N_TECLAS
from .sintetico import PERFILES


def leer_partitura_midi(ruta) -> dict:
    """MIDI -> notas en negras (N,3: altura, inicio, fin), cifra de compás y duración en negras."""
    import pretty_midi

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        pm = pretty_midi.PrettyMIDI(str(ruta))
    a_negras = lambda t: pm.time_to_tick(t) / pm.resolution  # noqa: E731
    notas = [
        (n.pitch, a_negras(n.start), a_negras(n.end))
        for inst in pm.instruments
        if not inst.is_drum
        for n in inst.notes
        if LA0 <= n.pitch < LA0 + N_TECLAS
    ]
    notas = np.array(sorted(notas, key=lambda x: (x[1], x[0])), dtype=np.float64).reshape(-1, 3)
    ts = pm.time_signature_changes[0] if pm.time_signature_changes else None
    num, den = (ts.numerator, ts.denominator) if ts else (4, 4)
    return dict(notas=notas, numerador=int(num), denominador=int(den), largo_negras=float(notas[:, 2].max()))


def tramos(pieza: dict, bpm_negra: float, dur_s: float, minimo_s: float = 20.0) -> list:
    """Corta la obra en tramos de ~dur_s que empiezan en barra de compás. Devuelve notas en segundos."""
    s_por_negra = 60.0 / bpm_negra
    compas_negras = pieza["numerador"] * 4.0 / pieza["denominador"]
    compases_por_tramo = max(1, int((dur_s - 2.0) / (compas_negras * s_por_negra)))
    n = pieza["notas"]
    out, ini = [], 0.0
    while ini < pieza["largo_negras"]:
        fin = ini + compases_por_tramo * compas_negras
        sel = n[(n[:, 1] >= ini - 1e-6) & (n[:, 1] < fin - 1e-6)].copy()
        if len(sel):
            sel[:, 1:] = (sel[:, 1:] - ini) * s_por_negra
            sel[:, 2] = np.minimum(sel[:, 2], (fin - ini) * s_por_negra)
            largo_s = float(sel[:, 2].max())
            if largo_s >= minimo_s:
                out.append(sel)
        ini = fin
    return out


def leer_manifiesto(dir_partituras: str | Path) -> list:
    ruta = Path(dir_partituras) / "manifiesto.csv"
    if not ruta.exists():
        raise FileNotFoundError(f"No está {ruta}. Correr antes: python scripts/descargar_partituras.py")
    with open(ruta, encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def separar_obras(filas: list, semilla: int, fracciones=(0.7, 0.15, 0.15)) -> dict:
    """Separa por obra (no por tramo), mezclando dentro de cada colección para que todas aparezcan en todos
    los conjuntos cuando alcanza."""
    rng = np.random.default_rng([semilla, 99])
    out = {"train": [], "valid": [], "test": []}
    colecciones: dict = {}
    for f in filas:
        colecciones.setdefault(f["coleccion"], []).append(f)
    for _, fs in sorted(colecciones.items()):
        fs = [fs[i] for i in rng.permutation(len(fs))]
        n_va = int(round(len(fs) * fracciones[1]))
        n_te = int(round(len(fs) * fracciones[2]))
        out["valid"] += fs[:n_va]
        out["test"] += fs[n_va : n_va + n_te]
        out["train"] += fs[n_va + n_te :]
    return out


def ejercicios_de_partituras(cfg, split: str, n: int, perfil: str, desfase_av_ms: float, j: int) -> list:
    """Hasta `n` ejercicios (tramos de obras reales) del conjunto `split`, con BPM de práctica del perfil."""
    d = cfg.datos
    obras = separar_obras(leer_manifiesto(d.dir_partituras), d.semilla_datos)[split]
    rng = np.random.default_rng([d.semilla_datos, 50 + j])
    candidatos = []
    for f in obras:
        pieza = leer_partitura_midi(Path(d.dir_partituras) / f["archivo"])
        p = perfil if perfil != "mixto" else ("adulto", "nino")[len(candidatos) % 2]
        bpm_negra = float(rng.uniform(*PERFILES[p].bpm))
        for k, notas in enumerate(tramos(pieza, bpm_negra, d.dur_s, minimo_s=min(20.0, d.dur_s / 2))):
            unidad = pieza["denominador"] / 4.0  # pulsos de la unidad del denominador por negra
            candidatos.append(
                dict(
                    id=f"{f['id']}@{k}",
                    partitura=notas,
                    T=int(np.ceil((notas[:, 2].max() + 1.0) / d.paso_s)),
                    bpm=bpm_negra * unidad,
                    compas=pieza["numerador"],
                    compas_txt=f"{pieza['numerador']}/{pieza['denominador']}",
                    perfil=p,
                    detector=d.detector,
                    desfase_av_ms=desfase_av_ms,
                    obra=f["id"],
                    licencia=f["licencia"],
                )
            )
    orden = rng.permutation(len(candidatos))
    return [candidatos[i] for i in orden[:n]]
