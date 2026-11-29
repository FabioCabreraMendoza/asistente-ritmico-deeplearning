"""Partitura como piano-roll, simulación de errores y etiquetas.

Formato de notas en todo el proyecto: arreglo (N, 3) con [altura MIDI, inicio_s, fin_s].
Formato de eventos: arreglo (E, 5) con [tipo, altura, t_inicio_s, desviacion_ms, duracion_s],
tipo 1 = correcta, 2 = omitida, 3 = agregada. Desviación = inicio tocado - inicio en partitura
(positivo = tarde).
"""

from __future__ import annotations

import numpy as np

from .constantes import CORRECTA, LA0, N_TECLAS, UNIDAD_DEV_MS

SALTOS_OMITIDA = np.array([-7, -5, -4, -3, -2, 2, 3, 4, 5, 7])


def notas_a_roll(notas, n_pasos: int, paso_s: float = 0.04):
    """Notas -> (frame, onset), ambos (n_pasos, 88). frame marca toda la duración; onset solo el inicio."""
    frame = np.zeros((n_pasos, N_TECLAS), np.float32)
    onset = np.zeros((n_pasos, N_TECLAS), np.float32)
    for p, on, off in np.asarray(notas, dtype=np.float64).reshape(-1, 3):
        k = int(p) - LA0
        if not 0 <= k < N_TECLAS:
            continue
        i0 = int(round(on / paso_s))
        i1 = max(i0 + 1, int(round(off / paso_s)))
        if i0 >= n_pasos or i0 < 0:
            continue
        onset[i0, k] = 1.0
        frame[i0 : min(i1, n_pasos), k] = 1.0
    return frame, onset


def _se_solapa(notas: list, p: int, on: float, off: float, margen: float = 0.05) -> bool:
    return any(int(q) == p and on < b + margen and a < off + margen for q, a, b in notas)


def simular_partitura(
    tocadas,
    rng: np.random.Generator,
    p_omit: float = 0.08,
    p_agr: float = 0.08,
    p_desv: float = 0.15,
    desv_ms=(60.0, 300.0),
):
    """Fabrica la partitura alterando lo que realmente se tocó. Devuelve (partitura (M,3), eventos (E,5)).

    - Agregada: la nota se tocó pero se quita de la partitura.
    - Desviada: la partitura tiene la nota desplazada `desv_ms`; queda como 'correcta' con desviación.
    - Omitida: se añade a la partitura una nota que no se tocó (cerca, en altura, de una tocada).

    Cambio respecto al notebook: la nota omitida se descarta si se solapa en el tiempo con otra
    de la misma tecla (antes solo se revisaba el inicio, y la etiqueta podía pisar a otra nota).
    """
    tocadas = np.asarray(tocadas, dtype=np.float64).reshape(-1, 3)
    partitura, eventos = [], []
    for p, on, off in tocadas:
        if rng.random() < p_agr:
            eventos.append((3, p, on, 0.0, off - on))
            continue
        dev = 0.0
        if rng.random() < p_desv:
            dev = float(rng.choice([-1, 1]) * rng.uniform(*desv_ms))
        on_ref, off_ref = on - dev / 1000.0, off - dev / 1000.0
        if on_ref < 0:
            on_ref, off_ref, dev = on, off, 0.0
        partitura.append((p, on_ref, off_ref))
        eventos.append((1, p, on, dev, off - on))
    if len(tocadas):
        tocadas_l = [tuple(n) for n in tocadas]
        omitidas: list = []
        for _ in range(int(round(p_omit * len(tocadas)))):
            for _intento in range(10):
                p0, on0, off0 = tocadas[rng.integers(len(tocadas))]
                p1 = int(p0) + int(rng.choice(SALTOS_OMITIDA))
                if not (LA0 <= p1 < LA0 + N_TECLAS):
                    continue
                if _se_solapa(tocadas_l, p1, on0, off0) or _se_solapa(omitidas, p1, on0, off0):
                    continue
                omitidas.append((p1, on0, off0))
                partitura.append((p1, on0, off0))
                eventos.append((2, p1, on0, 0.0, off0 - on0))
                break
    partitura = np.array(sorted(partitura, key=lambda n: n[1]), dtype=np.float64).reshape(-1, 3)
    eventos = np.array(sorted(eventos, key=lambda e: e[2]), dtype=np.float64).reshape(-1, 5)
    return partitura, eventos


def etiquetas_completas(eventos, T: int, paso_s: float = 0.04):
    """Etiquetas por paso y tecla.

    estado (T,88) entero: el estado cubre toda la duración de la nota (si solo se marcara el inicio,
    ~99.9 % de las celdas serían 'sin nota' y la red colapsaría).
    dev (T,88) en unidades de 100 ms y mask (T,88): solo en el inicio de notas emparejadas.
    """
    estado = np.zeros((T, N_TECLAS), np.int64)
    dev = np.zeros((T, N_TECLAS), np.float32)
    mask = np.zeros((T, N_TECLAS), np.float32)
    for tipo, p, t, d, dur in np.asarray(eventos, dtype=np.float64).reshape(-1, 5):
        k, i = int(p) - LA0, int(round(t / paso_s))
        if 0 <= k < N_TECLAS and 0 <= i < T:
            i1 = min(T, max(i + 1, int(round((t + dur) / paso_s))))
            estado[i:i1, k] = int(tipo)
            if int(tipo) == CORRECTA:
                dev[i, k] = d / UNIDAD_DEV_MS
                mask[i, k] = 1.0
    return estado, dev, mask
