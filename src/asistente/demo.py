"""Demo con una grabación propia: un integrante toca una partitura con metrónomo, grabado con webcam y USB-MIDI.

Lo que falta para pasar de PianoVAM a una grabación cualquiera (el video y el audio pasan por V2N y la CRNN
reales en `scripts/demo_propia.py`; aquí solo la parte sin detectores, para poder probarla sin GPU):

- Leer la partitura (MIDI de Mutopia) y pasarla a segundos con el BPM del metrónomo.
- Alinear en el tiempo tres relojes distintos: el del video/audio, el del MIDI grabado por USB (lo inicia otro
  programa) y el de la partitura (el "0 s" es el primer pulso del compás 1). Se busca el corrimiento que mejor
  hace coincidir los inicios de nota (correlación, como `pianovam.desfase_av` pero en un rango amplio).
- Sacar los errores REALES de lo tocado: el MIDI del teclado es la respuesta exacta de lo que se tocó. Cada nota
  escrita se empareja con una nota tocada de la misma tecla (uno a uno, programación dinámica como en E23):
  emparejada = correcta (con su desviación en ms), sin pareja = no tocada, tocada sin pareja = de más.

Limitación: el "0 s" se estima con la propia interpretación (el corrimiento que mejor alinea la partitura). Si el
estudiante va todo el tiempo atrasado respecto del clic, ese atraso común queda absorbido; las desviaciones de
cada nota respecto de las demás sí se miden.
"""

from __future__ import annotations

import numpy as np

from .constantes import AGREGADA, CORRECTA, LA0, N_TECLAS, OMITIDA
from .metricas import _emparejar_1d, f1_binario, f1_onsets
from .partitura import notas_a_roll


def partitura_en_segundos(ruta_mid, bpm_negra: float) -> dict:
    """MIDI de la partitura -> notas en segundos (N,3) al tempo del metrónomo (negras por minuto), con compás."""
    from .partituras import leer_partitura_midi

    pieza = leer_partitura_midi(ruta_mid)
    notas = pieza["notas"].copy()
    notas[:, 1:] *= 60.0 / bpm_negra
    return dict(
        notas=notas,
        bpm=bpm_negra * pieza["denominador"] / 4.0,  # en la unidad del pulso del compás (como `partituras`)
        compas=pieza["numerador"],
        compas_txt=f"{pieza['numerador']}/{pieza['denominador']}",
        dur_s=float(notas[:, 2].max()),
    )


def notas_midi(ruta) -> np.ndarray:
    """MIDI grabado (USB del teclado) -> notas (N,3: altura, inicio s, fin s) dentro de las 88 teclas."""
    import warnings

    import pretty_midi

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        pm = pretty_midi.PrettyMIDI(str(ruta))
    n = [
        (x.pitch, x.start, x.end)
        for inst in pm.instruments
        if not inst.is_drum
        for x in inst.notes
        if LA0 <= x.pitch < LA0 + N_TECLAS
    ]
    return np.array(sorted(n, key=lambda x: (x[1], x[0])), dtype=np.float64).reshape(-1, 3)


def _dilatar(R: np.ndarray, pasos: int) -> np.ndarray:
    """Ensancha cada inicio unos pasos, con peso menor lejos del centro (así una coincidencia exacta gana)."""
    out = R.copy()
    for k in range(1, pasos + 1):
        w = 1.0 - k / (pasos + 1)
        out[k:] = np.maximum(out[k:], w * R[:-k])
        out[:-k] = np.maximum(out[:-k], w * R[k:])
    return out


def mejor_corrimiento(ref: np.ndarray, senal: np.ndarray, k_min: int, k_max: int, tolerancia: int = 1) -> int:
    """El corrimiento k (en pasos) que maximiza sum_t ref[t] * senal[t + k], con k_min <= k <= k_max.

    ref y senal: (T, 88), p. ej. inicios de la partitura y salida de inicios de la CRNN. `tolerancia` ensancha
    ref unos pasos para que una nota un poco corrida también sume. Por FFT: un rango de minutos no cuesta nada.
    """
    ref = _dilatar(np.asarray(ref, np.float64), tolerancia)
    senal = np.asarray(senal, np.float64)
    n = len(ref) + len(senal)
    corr = np.fft.irfft(np.fft.rfft(senal, n, axis=0) * np.conj(np.fft.rfft(ref, n, axis=0)), n, axis=0).sum(1)
    ks = np.arange(k_min, k_max + 1)
    vals = corr[ks % n]
    return int(ks[np.argmax(vals)])  # ante un empate, el primero (el más chico)


def eventos_reales(partitura: np.ndarray, tocadas: np.ndarray, radio_ms: float = 350.0) -> np.ndarray:
    """Errores reales a partir de lo tocado (MIDI) y lo escrito, ambos en segundos y en el mismo reloj.

    Devuelve eventos (E,5) con el formato de `partitura.simular_interpretacion` (tipo, tecla MIDI, inicio, desviación
    en ms, duración), listos para `partitura.etiquetas_completas`. `radio_ms`: una nota tocada más lejos que esto de
    su lugar cuenta como "no tocada" + "de más" (la simulación desvía hasta 300 ms).
    """
    partitura = np.asarray(partitura, np.float64).reshape(-1, 3)
    tocadas = np.asarray(tocadas, np.float64).reshape(-1, 3)
    eventos = []
    for p in sorted(set(partitura[:, 0].astype(int)) | set(tocadas[:, 0].astype(int))):
        esc = partitura[partitura[:, 0] == p]
        toc = tocadas[tocadas[:, 0] == p]
        esc_ms = [int(round(x * 1000)) for x in esc[:, 1]]
        toc_ms = [int(round(x * 1000)) for x in toc[:, 1]]
        pares = _emparejar_1d(esc_ms, toc_ms, int(radio_ms))
        usadas = set()
        for i, (_, on, off) in enumerate(esc):
            if esc_ms[i] in pares:
                j = toc_ms.index(pares[esc_ms[i]])
                usadas.add(j)
                _, on_t, off_t = toc[j]
                eventos.append((CORRECTA, p, on_t, (on_t - on) * 1000.0, off_t - on_t))
            else:
                eventos.append((OMITIDA, p, on, 0.0, off - on))
        for j, (_, on_t, off_t) in enumerate(toc):
            if j not in usadas:
                eventos.append((AGREGADA, p, on_t, 0.0, off_t - on_t))
    eventos = sorted(eventos, key=lambda e: (e[2], e[1]))
    return np.array(eventos, dtype=np.float64).reshape(-1, 5)


def correr_notas(notas: np.ndarray, segundos: float) -> np.ndarray:
    """Corre todas las notas en el tiempo (positivo = más tarde)."""
    out = np.asarray(notas, np.float64).reshape(-1, 3).copy()
    out[:, 1:] += segundos
    return out


def f1_detectores(V: np.ndarray, A: np.ndarray, tocadas: np.ndarray, paso_s: float = 0.04) -> dict:
    """F1 de los detectores contra lo tocado (MIDI del teclado): key hold de V2N (umbral 0.5) e inicios de la CRNN.
    Es la misma medida que `docs/resultados/detectores_test.md` (V2N 0.918 y CRNN 0.969 en PianoVAM test)."""
    T = min(len(V), len(A))
    frame, onset = notas_a_roll(tocadas, T, paso_s)
    return dict(video=f1_binario(frame, V[:T] > 0.5), audio=f1_onsets(onset, A[:T]))


def posicion_tecla(k: int) -> float:
    """Posición horizontal (0 a 1) del centro de la tecla k (0 = La0) en un teclado de 88, para dibujar."""
    blancas = [i for i in range(N_TECLAS) if (i + LA0) % 12 not in (1, 3, 6, 8, 10)]
    if k in blancas:
        return (blancas.index(k) + 0.5) / len(blancas)
    return (blancas.index(k - 1) + 1.0) / len(blancas)  # negra: en la unión de las dos blancas vecinas
