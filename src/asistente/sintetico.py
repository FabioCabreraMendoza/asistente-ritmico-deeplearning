"""Grabaciones sintéticas: lo que se tocó y lo que 'verían' los detectores congelados.

Sirven para probar el flujo y para experimentar con condiciones que PianoVAM no tiene (perfil de
niño, detectores más ruidosos, desfase audio/video). NO son resultados del proyecto real.

Dos simuladores de detector:
- `simple`: el del notebook original (video = nota sostenida + ruido; audio = inicio + desenfoque).
  Es casi perfecto, así que cualquier modelo saca F1 cercano a 1 y no se pueden comparar métodos.
- `calibrado`: añade los errores típicos de cada detector (notas perdidas, tecla vecina encendida,
  bordes corridos, oclusión por la mano, inicios falsos en la octava, jitter temporal). Sus
  parámetros se ajustaron para que, en el perfil adulto, el F1 del detector simulado se parezca al
  publicado: V2N frame F1 90.9 % en PianoVAM y CRNN onset F1 96.7 % en MAESTRO
  (ver `scripts/calibrar_detectores.py`). El perfil niño es una SUPOSICIÓN (no hay datos de niños).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .constantes import LA0, N_TECLAS
from .partitura import notas_a_roll


@dataclass(frozen=True)
class Perfil:
    # Interpretación
    bpm: tuple = (60.0, 100.0)
    jitter_ms: float = 15.0  # ruido del inicio respecto al pulso
    deriva_tempo: float = 0.0  # desviación típica del cambio de tempo por pulso (multiplicativo)
    legato: tuple = (0.9, 0.9)  # fracción de la duración nominal que se sostiene la tecla
    p_acorde: float = 0.3  # intervalo de tercera o quinta sobre la melodía
    p_bajo: float = 0.0  # nota de mano izquierda al inicio de cada compás
    # Modo metrónomo (simulacion.modo = desde_partitura): cómo se separa el estudiante del clic
    m_jitter_ms: float = 12.0  # ruido de cada inicio respecto al clic
    m_deriva_ms: float = 0.0  # deriva que se acumula y se corrige poco a poco (AR(1), coef. 0.8)
    # Detector de video (key hold)
    v_conf: tuple = (0.75, 0.98)
    v_perdida: float = 0.06
    v_sd_ini: float = 0.5  # en pasos de la rejilla
    v_sd_fin: float = 0.9
    v_vecina: float = 0.10
    v_ruido: float = 0.05
    v_oclusion_min: float = 2.0  # oclusiones por minuto
    # Detector de audio (onset)
    a_amp: tuple = (0.7, 1.0)
    a_perdida: float = 0.035
    a_sd_ms: float = 8.0
    a_falso: float = 0.03
    a_ruido: float = 0.03


PERFILES = {
    "adulto": Perfil(),
    # Suposiciones de diseño para un niño en clase: más lento, menos regular, toca más suave
    # (inicios de audio más débiles) y tapa más el teclado con las manos.
    "nino": Perfil(
        bpm=(50.0, 80.0),
        jitter_ms=40.0,
        deriva_tempo=0.02,
        legato=(0.55, 0.95),
        p_acorde=0.1,
        p_bajo=0.2,
        m_jitter_ms=30.0,
        m_deriva_ms=10.0,
        v_perdida=0.10,
        v_sd_ini=0.8,
        v_sd_fin=1.3,
        v_vecina=0.15,
        v_oclusion_min=5.0,
        a_amp=(0.45, 0.95),
        a_perdida=0.05,
        a_sd_ms=12.0,
    ),
    # Detectores simulados para notas REALES de PianoVAM (fuente pianovam_midi). Las notas de PianoVAM
    # son mucho más cortas (mediana 0.06-0.18 s) que las de los ejercicios, y con el perfil adulto el
    # video simulado daba F1 ~0.82 en vez de 0.909 (el bordes pesan más en notas cortas). Recalibrado
    # sobre 8 grabaciones reales (180 s cada una) para acercarse a lo publicado EN PianoVAM.
    "pianovam": Perfil(v_sd_ini=0.18, v_sd_fin=0.3, v_perdida=0.045, v_vecina=0.08, a_perdida=0.045),
}


def generar_interpretacion(rng: np.random.Generator, perfil: Perfil, dur_s: float = 60.0):
    """Melodía con saltos cortos (como un ejercicio de clase) y acordes o bajos opcionales."""
    bpm = float(rng.uniform(*perfil.bpm))
    beat = 60.0 / bpm
    notas, t, pit, n_pulso, tempo = [], 0.0, int(rng.integers(55, 72)), 0.0, 1.0
    while t < dur_s - 2:
        dur_p = float(rng.choice([0.5, 1, 1, 2]))
        dur = beat * dur_p * tempo
        pit = int(np.clip(pit + int(rng.choice([-5, -2, -1, 0, 1, 2, 5])), 48, 84))
        on = max(0.0, t + float(rng.normal(0, perfil.jitter_ms / 1000.0)))
        off = t + dur * float(rng.uniform(*perfil.legato))
        notas.append((pit, on, off))
        if rng.random() < perfil.p_acorde:
            notas.append((pit + int(rng.choice([4, 7])), on, off))
        if perfil.p_bajo and n_pulso % 4 == 0 and rng.random() < perfil.p_bajo:
            notas.append((int(rng.integers(36, 48)), on, t + 2 * beat * tempo * 0.9))
        t += dur
        n_pulso += dur_p
        if perfil.deriva_tempo:
            tempo = float(np.clip(tempo * np.exp(rng.normal(0, perfil.deriva_tempo)), 0.85, 1.15))
    notas = np.array(notas, dtype=np.float64).reshape(-1, 3)
    return notas[np.argsort(notas[:, 1], kind="stable")], bpm


COMPASES = (2, 3, 4)  # pulsos por compás posibles en un ejercicio (2/4, 3/4, 4/4)


def generar_ejercicio(rng: np.random.Generator, perfil: Perfil, dur_s: float = 60.0):
    """Partitura de un ejercicio con metrónomo: notas exactamente en la rejilla del pulso.

    Devuelve (partitura (N,3), bpm, pulsos_compas). La partitura trae el BPM y el compás, como en
    clase: el asistente los lee de ahí (no los adivina del audio).
    """
    bpm = float(rng.uniform(*perfil.bpm))
    compas = int(rng.choice(COMPASES))
    beat = 60.0 / bpm
    notas, n_pulso, pit = [], 0.0, int(rng.integers(55, 72))
    while n_pulso * beat < dur_s - 2:
        dur_p = float(rng.choice([0.5, 1, 1, 2]))
        if np.floor(n_pulso / compas) != np.floor((n_pulso + dur_p - 1e-9) / compas):
            dur_p = float(np.ceil(n_pulso / compas + 1e-9) * compas - n_pulso)  # no cruzar la barra
        pit = int(np.clip(pit + int(rng.choice([-5, -2, -1, 0, 1, 2, 5])), 48, 84))
        on, off = n_pulso * beat, (n_pulso + dur_p * 0.95) * beat
        notas.append((pit, on, off))
        if rng.random() < perfil.p_acorde:
            notas.append((pit + int(rng.choice([4, 7])), on, off))
        if perfil.p_bajo and n_pulso % compas == 0 and rng.random() < perfil.p_bajo:
            notas.append((int(rng.integers(36, 48)), on, on + compas * beat * 0.95))
        n_pulso += dur_p
    notas = np.array(notas, dtype=np.float64).reshape(-1, 3)
    return notas[np.argsort(notas[:, 1], kind="stable")], bpm, compas


def canales_pulso(T: int, paso_s: float, bpm, compas) -> np.ndarray:
    """(T, 2): 1 en el paso de cada clic del metrónomo y 1 en cada inicio de compás (el reloj empieza en 0 s)."""
    P = np.zeros((T, 2), np.float32)
    if not bpm:
        return P  # sin partitura con tempo (p. ej. PianoVAM): canales en cero
    t = np.arange(0, T * paso_s, 60.0 / bpm)
    i = np.round(t / paso_s).astype(int)
    ok = i < T
    P[i[ok], 0] = 1.0
    P[i[ok][np.arange(ok.sum()) % int(compas or 4) == 0], 1] = 1.0
    return P


def simular_detectores(notas, T, paso_s, rng, perfil: str, detector: str):
    pf = PERFILES[perfil]
    if detector == "simple":
        return detectores_simples(notas, T, paso_s, rng)
    if detector == "calibrado":
        return video_calibrado(notas, T, paso_s, rng, pf), audio_calibrado(notas, T, paso_s, rng, pf)
    raise ValueError(f"detector desconocido: {detector}")


def ejercicio_sintetico(
    rng,
    idx: int,
    dur_s: float = 60.0,
    paso_s: float = 0.04,
    perfil: str = "adulto",
    detector: str = "calibrado",
    desfase_av_ms: float = 0.0,
):
    """Grabación en modo metrónomo: solo se fija la partitura; lo tocado y los detectores se sortean en
    `datos.preparar` (de nuevo en cada época de entrenamiento)."""
    partitura, bpm, compas = generar_ejercicio(rng, PERFILES[perfil], dur_s)
    return dict(
        id=f"ejercicio_{perfil}_{idx}",
        partitura=partitura,
        T=int(round(dur_s / paso_s)),
        bpm=bpm,
        compas=compas,
        perfil=perfil,
        detector=detector,
        desfase_av_ms=desfase_av_ms,
    )


def detectores_simples(notas, T, paso_s, rng):
    """Copia del simulador del notebook original."""
    frame, onset = notas_a_roll(notas, T, paso_s)
    V = np.clip(frame * 0.9 + 0.08 * np.abs(rng.standard_normal(frame.shape)), 0, 1)
    A = onset.copy()
    A[1:] = np.maximum(A[1:], 0.5 * onset[:-1])
    A[:-1] = np.maximum(A[:-1], 0.5 * onset[1:])
    A = np.clip(A + 0.03 * np.abs(rng.standard_normal(A.shape)), 0, 1)
    return V.astype(np.float32), A.astype(np.float32)


def video_calibrado(notas, T, paso_s, rng, pf: Perfil):
    V = np.abs(rng.normal(0, pf.v_ruido, (T, N_TECLAS)))
    for p, on, off in notas:
        k = int(p) - LA0
        if not 0 <= k < N_TECLAS:
            continue
        conf = rng.uniform(0.05, 0.4) if rng.random() < pf.v_perdida else rng.uniform(*pf.v_conf)
        i0 = int(round(on / paso_s + rng.normal(0, pf.v_sd_ini)))
        i1 = int(round(off / paso_s + rng.normal(0, pf.v_sd_fin)))
        i0, i1 = max(0, i0), min(T, max(i0 + 1, i1))
        if i0 >= T:
            continue
        V[i0:i1, k] = np.maximum(V[i0:i1, k], conf + rng.normal(0, 0.04, i1 - i0))
        if rng.random() < pf.v_vecina:  # la tecla de al lado parece hundida (error típico visual)
            kk = k + int(rng.choice([-1, 1]))
            if 0 <= kk < N_TECLAS:
                a = i0 + int(rng.integers(0, max(1, (i1 - i0) // 2)))
                V[a:i1, kk] = np.maximum(V[a:i1, kk], rng.uniform(0.4, 0.8))
    for _ in range(rng.poisson(pf.v_oclusion_min * T * paso_s / 60.0)):  # la mano tapa unas teclas
        a = int(rng.integers(0, T))
        b = min(T, a + int(rng.uniform(0.5, 1.5) / paso_s))
        k0 = int(rng.integers(0, N_TECLAS - 12))
        V[a:b, k0 : k0 + 12] *= 0.3
    return np.clip(V, 0, 1).astype(np.float32)


def audio_calibrado(notas, T, paso_s, rng, pf: Perfil):
    f = int(round(paso_s / 0.01))  # la CRNN sale a 10 ms; luego se baja a la rejilla con máximo
    if abs(f * 0.01 - paso_s) > 1e-9:
        raise ValueError("paso_s debe ser múltiplo de 10 ms (resolución de la CRNN)")
    T10 = T * f
    A = np.abs(rng.normal(0, pf.a_ruido, (T10, N_TECLAS)))
    idx = np.arange(-3, 4)

    def pico(k, t_s, amp):
        j = t_s / 0.01
        jj = int(round(j)) + idx
        ok = (jj >= 0) & (jj < T10)
        A[jj[ok], k] = np.maximum(A[jj[ok], k], amp * np.exp(-0.5 * ((jj[ok] - j) / 1.0) ** 2))

    for p, on, _off in notas:
        k = int(p) - LA0
        if not 0 <= k < N_TECLAS:
            continue
        amp = rng.uniform(0.1, 0.45) if rng.random() < pf.a_perdida else rng.uniform(*pf.a_amp)
        pico(k, on + rng.normal(0, pf.a_sd_ms / 1000.0), amp)
        if rng.random() < pf.a_falso:  # armónico: inicio falso una octava arriba o abajo
            kk = k + int(rng.choice([-12, 12]))
            if 0 <= kk < N_TECLAS:
                pico(kk, on, rng.uniform(0.3, 0.7))
    A = A.reshape(T, f, N_TECLAS).max(axis=1)
    return np.clip(A, 0, 1).astype(np.float32)


def desplazar(X: np.ndarray, pasos: int) -> np.ndarray:
    """Corre una señal en el tiempo (positivo = más tarde), rellenando con ceros."""
    if pasos == 0:
        return X
    Y = np.zeros_like(X)
    if pasos > 0:
        Y[pasos:] = X[:-pasos]
    else:
        Y[:pasos] = X[-pasos:]
    return Y


def grabacion_sintetica(
    rng: np.random.Generator,
    idx: int,
    dur_s: float = 60.0,
    paso_s: float = 0.04,
    perfil: str = "adulto",
    detector: str = "calibrado",
    desfase_av_ms: float = 0.0,
):
    pf = PERFILES[perfil]
    notas, bpm = generar_interpretacion(rng, pf, dur_s)
    T = int(round(dur_s / paso_s))
    if detector == "simple":
        V, A = detectores_simples(notas, T, paso_s, rng)
    elif detector == "calibrado":
        V, A = video_calibrado(notas, T, paso_s, rng, pf), audio_calibrado(notas, T, paso_s, rng, pf)
    else:
        raise ValueError(f"detector desconocido: {detector}")
    V = desplazar(V, int(round(desfase_av_ms / 1000.0 / paso_s)))
    return dict(id=f"sintetica_{perfil}_{idx}", tocadas=notas, V=V, A=A, T=T, bpm=bpm, perfil=perfil)
