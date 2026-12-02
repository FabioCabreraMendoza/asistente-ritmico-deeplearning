"""Grabaciones -> entradas (T, 264) y etiquetas, y ventanas de entrenamiento.

No depende de torch: `Ventanas` devuelve arreglos numpy y el DataLoader los convierte a tensores.
Así las pruebas de esta parte corren en el CI sin instalar PyTorch.
"""

from __future__ import annotations

import numpy as np

from .config import Config
from .partitura import etiquetas_completas, notas_a_roll, simular_interpretacion, simular_partitura
from .sintetico import PERFILES, canales_pulso, desplazar, ejercicio_sintetico, grabacion_sintetica, simular_detectores

SPLITS = ("train", "valid", "test")


def _perfil_de(perfil: str, i: int) -> str:
    if perfil == "mixto":
        return ("adulto", "nino")[i % 2]
    return perfil


def armar_grabaciones(cfg: Config) -> dict:
    """Devuelve {'train': [...], 'valid': [...], 'test': [...]} con grabaciones (dict con V, A, tocadas, T, bpm).

    Se separa siempre por grabación, nunca por ventana, para que no se filtre información.
    """
    d = cfg.datos
    n = {"train": d.n_train, "valid": d.n_valid, "test": d.n_test}
    metronomo = cfg.simulacion.modo == "desde_partitura"
    if cfg.simulacion.modo not in ("desde_tocado", "desde_partitura"):
        raise ValueError(f"simulacion.modo desconocido: {cfg.simulacion.modo}")
    fuentes = {"train": d.fuente, "valid": d.fuente_eval or d.fuente, "test": d.fuente_eval or d.fuente}
    if all(f in ("sintetica", "partituras", "mixta") for f in fuentes.values()):
        if not metronomo and any(f != "sintetica" for f in fuentes.values()):
            raise ValueError("las partituras reales se usan en modo metrónomo: simulacion.modo = desde_partitura")
        out = {}
        for j, split in enumerate(SPLITS):
            perfil = d.perfil_train if split == "train" else d.perfil_eval
            desfase = 0.0 if split == "train" else d.desfase_av_ms_eval
            out[split] = _grabaciones_de(fuentes[split], cfg, split, j, n[split], perfil, desfase, metronomo)
        return out
    if metronomo:
        raise ValueError("PianoVAM y MAESTRO no tienen partitura ni metrónomo: usar simulacion.modo = desde_tocado")
    if d.fuente == "pianovam" and not d.fuente_eval:  # video y audio reales (todos los splits juntos)
        from . import pianovam

        return pianovam.grabaciones_reales(cfg, n)
    out = {}
    for split in SPLITS:
        partes = fuentes[split].split("+")
        cuantas = [n[split] // len(partes) + (1 if i < n[split] % len(partes) else 0) for i in range(len(partes))]
        out[split], faltan = [], 0
        for parte, k in zip(partes, cuantas):
            k += faltan  # si la fuente anterior no alcanzó (PianoVAM tiene 53 de train), completa esta
            pedido = {s: (k if s == split else 0) for s in SPLITS}  # mismo orden de splits: mismas semillas
            nuevas = _interpretaciones_reales(parte, cfg, pedido)[split]
            faltan = k - len(nuevas)
            if faltan and len(partes) > 1:
                print(f"  {parte}: {len(nuevas)} de {k} en {split}; faltan {faltan}, pasan a la fuente siguiente")
            out[split] += nuevas
    return out


def _interpretaciones_reales(fuente: str, cfg: Config, pedido: dict) -> dict:
    """Interpretaciones humanas reales (MIDI) con detectores simulados, modo desde_tocado. Con `pianovam`, los
    detectores son los reales (V2N y la CRNN, `pianovam.grabaciones_reales`)."""
    if fuente == "pianovam_midi":
        from . import pianovam

        return pianovam.grabaciones_midi_con_detectores_simulados(cfg, pedido)
    if fuente == "pianovam":  # video y audio reales por V2N y la CRNN (solo para evaluar, E26)
        from . import pianovam

        return pianovam.grabaciones_reales(cfg, pedido)
    if fuente == "maestro_midi":
        from .maestro import grabaciones_maestro_midi

        return grabaciones_maestro_midi(cfg, pedido)
    raise ValueError(f"fuente desconocida: {fuente}")


def _grabaciones_de(
    fuente: str, cfg: Config, split: str, j: int, n: int, perfil: str, desfase: float, metronomo: bool
) -> list:
    d = cfg.datos
    n_part = n if fuente == "partituras" else (n // 2 if fuente == "mixta" else 0)
    rng = np.random.default_rng([d.semilla_datos, j])  # igual que antes: las sintéticas no cambian
    crear = ejercicio_sintetico if metronomo else grabacion_sintetica
    out = [crear(rng, i, d.dur_s, d.paso_s, _perfil_de(perfil, i), d.detector, desfase) for i in range(n - n_part)]
    if n_part:
        from .partituras import ejercicios_de_partituras

        out += ejercicios_de_partituras(cfg, split, n_part, perfil, desfase, j)
    return out


def preparar(g: dict, cfg: Config, rng: np.random.Generator, entrenamiento: bool):
    """Sortea errores y aplica los aumentos. -> X (T,264) (o (T,266) con pulso), estado, dev, mask.

    desde_tocado: lo tocado y los detectores están fijos en `g`; se fabrica la partitura.
    desde_partitura: la partitura está fija en `g`; se simulan lo tocado y los detectores.
    """
    s, a, d = cfg.simulacion, cfg.aumentos, cfg.datos
    if "partitura" in g:  # modo metrónomo
        pf = PERFILES[g["perfil"]]
        partitura = g["partitura"]
        tocadas, ev = simular_interpretacion(
            partitura, rng, s.p_omit, s.p_agr, s.p_desv, s.desv_ms, pf.m_jitter_ms, pf.m_deriva_ms
        )
        V, A = simular_detectores(tocadas, g["T"], d.paso_s, rng, g["perfil"], g["detector"])
        V = desplazar(V, int(round(g.get("desfase_av_ms", 0.0) / 1000.0 / d.paso_s)))
    else:
        partitura, ev = simular_partitura(g["tocadas"], rng, s.p_omit, s.p_agr, s.p_desv, s.desv_ms)
        V, A = g["V"], g["A"]
    S, _ = notas_a_roll(partitura, g["T"], d.paso_s)
    if entrenamiento:
        if a.desfase_av_ms:
            V = desplazar(V, int(round(rng.uniform(-a.desfase_av_ms, a.desfase_av_ms) / 1000.0 / d.paso_s)))
        if a.escala_ganancia:
            V = V * rng.uniform(1 - a.escala_ganancia, 1.0)
            A = A * rng.uniform(1 - a.escala_ganancia, 1.0)
        if a.ruido:
            V = np.clip(V + rng.normal(0, a.ruido, V.shape), 0, 1)
            A = np.clip(A + rng.normal(0, a.ruido, A.shape), 0, 1)
    columnas = [V, A, S]
    if "pulso" in cfg.modelo.entradas:
        columnas.append(canales_pulso(g["T"], d.paso_s, g.get("bpm"), g.get("compas")))
    X = np.concatenate(columnas, axis=1).astype(np.float32)
    est, dev, m = etiquetas_completas(ev, g["T"], d.paso_s, cfg.modelo.ancla_dev)
    return X, est, dev, m


class Ventanas:
    """Ventanas de `ventana` pasos. En entrenamiento la partitura y los errores se sortean de nuevo
    en cada época (para que la red no memorice los errores). En valid/test quedan fijos."""

    def __init__(self, grabaciones: list, cfg: Config, entrenamiento: bool, semilla: int):
        self.g, self.cfg, self.entr, self.semilla = grabaciones, cfg, entrenamiento, semilla
        self.ep_actual = None
        self.nueva_epoca(0)

    def nueva_epoca(self, ep: int):
        if not self.entr or not self.cfg.simulacion.resortear_por_epoca:
            ep = 0
        if ep == self.ep_actual:
            return
        self.ep_actual = ep
        W, H = self.cfg.datos.ventana, self.cfg.datos.salto
        self.datos, self.idx = [], []
        for r, g in enumerate(self.g):
            rng = np.random.default_rng([self.semilla, ep, r])
            self.datos.append(preparar(g, self.cfg, rng, self.entr))
            self.idx += [(r, s) for s in range(0, g["T"] - W + 1, H)]

    def __len__(self):
        return len(self.idx)

    def __getitem__(self, i):
        r, s = self.idx[i]
        sl = slice(s, s + self.cfg.datos.ventana)
        return tuple(np.ascontiguousarray(a[sl]) for a in self.datos[r])

    def conteo_clases(self) -> np.ndarray:
        cnt = np.zeros(4)
        for _, est, _, _ in self.datos:
            cnt += np.bincount(est.ravel(), minlength=4)
        return cnt
