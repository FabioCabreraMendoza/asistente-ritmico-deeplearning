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


# --------------------------------------------------------------------------------- en vivo (MIDI del teclado)
def entradas_desde_midi(tocadas: np.ndarray, T: int, paso_s: float = 0.04, semilla: int = 0):
    """Video y audio "perfectos" a partir del MIDI del teclado: el mismo simulador con el que se entrenó la red de
    la demo (`sintetico.detectores_simples`, `configs/demo_midi.yaml`). Se saltan V2N y la CRNN."""
    from .sintetico import detectores_simples

    return detectores_simples(tocadas, T, paso_s, np.random.default_rng(semilla))


class EnVivo:
    """Procesa la interpretación a medida que llega, ventana por ventana, como `entrenamiento.predecir_grabacion`.

    Cada `salto` pasos (1 s) se cierra una ventana de `ventana` pasos (2 s) y la red la predice. Un paso ya no
    cambia cuando le llegaron todas sus ventanas: es "firme". Los avisos se calculan con el mismo reporte que fuera
    de línea (`reporte.reporte_hibrido`) sobre la parte firme y se entregan una sola vez, con `margen` pasos de
    resguardo (el emparejamiento con el audio busca hasta 320 ms alrededor). Retraso típico: 2 a 3 s.

    predecir_ventana: X (ventana, 264) -> (prob (ventana, 88, 4), dev (ventana, 88) en 100 ms), o None para usar la
    regla sola (sin red).
    """

    def __init__(self, partitura_s, bpm: float, compas: int, predecir_ventana=None, ventana: int = 50,
                 salto: int = 25, paso_s: float = 0.04, margen: int = 10, min_pasos: int = 1, tol_ms: float = 50.0,
                 agregadas: str = "emparejado", ms: str = "promedio"):  # fmt: skip
        self.part = np.asarray(partitura_s, np.float64).reshape(-1, 3)
        self.T = int(np.ceil(self.part[:, 2].max() / paso_s)) + int(2.0 / paso_s)  # 2 s después de la última nota
        self.T += (-(self.T - ventana)) % salto  # que la última ventana termine justo en T
        self.S, _ = notas_a_roll(self.part, self.T, paso_s)
        self.bpm, self.compas, self.paso, self.W, self.H = bpm, compas, paso_s, ventana, salto
        self.pred, self.margen, self.min_pasos, self.tol, self.agregadas = (
            predecir_ventana,
            margen,
            min_pasos,
            tol_ms,
            agregadas,
        )
        self.ms = ms if predecir_ventana is not None else "regla"
        self.X = np.zeros((self.T, 3 * N_TECLAS), np.float32)
        self.X[:, 2 * N_TECLAS :] = self.S
        self.prob = np.zeros((self.T, N_TECLAS, 4), np.float32)
        self.dev = np.zeros((self.T, N_TECLAS), np.float32)
        self.cuenta = np.zeros((self.T, 1), np.float32)
        self.siguiente = 0  # inicio de la próxima ventana por procesar
        self.entregados: set = set()

    @property
    def firme(self) -> int:
        """Pasos que ya no van a cambiar: todos los anteriores al inicio de la próxima ventana."""
        return self.T if self.siguiente + self.W > self.T else self.siguiente

    def actualizar(self, tocadas: np.ndarray, t_s: float) -> list:
        """Lo tocado hasta ahora (notas en segundos desde el compás 1; las que siguen sonando, con fin = t_s) y la
        hora actual. Procesa las ventanas que ya terminaron y devuelve los avisos nuevos."""
        paso_ahora = int(t_s / self.paso)
        nuevas = False
        while self.siguiente + self.W <= min(paso_ahora, self.T):
            s, e = self.siguiente, self.siguiente + self.W
            V, A = entradas_desde_midi(tocadas, self.T, self.paso)
            self.X[s:e, :N_TECLAS], self.X[s:e, N_TECLAS : 2 * N_TECLAS] = V[s:e], A[s:e]
            if self.pred is not None:
                p, d = self.pred(self.X[s:e])
                self.prob[s:e] += p
                self.dev[s:e] += d
                self.cuenta[s:e] += 1
            self.siguiente += self.H
            nuevas = True
        return self._avisos(final=False) if nuevas else []

    def terminar(self, tocadas: np.ndarray) -> list:
        """Procesa lo que falta y devuelve los avisos que no se habían entregado."""
        self.actualizar(tocadas, self.T * self.paso + 1.0)
        return self._avisos(final=True)

    def reporte_completo(self) -> list:
        """Todos los avisos de la interpretación, como el reporte fuera de línea."""
        return self._calcular(self.firme)

    def _calcular(self, n: int) -> list:
        from .linea_base import predecir_regla
        from .reporte import reporte_hibrido

        if n <= 0:
            return []
        X = self.X[:n]
        if self.pred is None:
            estado, dev_red = predecir_regla(X, self.paso, ancla="partitura")[0], None
        else:
            c = np.maximum(self.cuenta[:n], 1)
            estado, dev_red = (self.prob[:n] / c[:, :, None]).argmax(-1), self.dev[:n] / c
        return reporte_hibrido(estado, X, self.bpm, self.compas, self.paso, self.tol, self.min_pasos,
                               dev_red=dev_red, ms=self.ms, agregadas=self.agregadas)  # fmt: skip

    def _avisos(self, final: bool) -> list:
        n = self.firme
        limite = n if final else n - self.margen
        nuevos = []
        for a in self._calcular(n):
            clave = (a.tipo, a.tecla, a.paso)
            if a.paso < limite and clave not in self.entregados:
                self.entregados.add(clave)
                nuevos.append(a)
        return nuevos


def predictor_de_ventana(carpeta: str):
    """Red guardada (config.yaml + modelo_*.pt) -> (cfg, f(X ventana) -> (prob, dev)) para `EnVivo`."""
    import glob
    from pathlib import Path

    import torch

    from . import config as C
    from .entrenamiento import elegir_dispositivo
    from .modelo import AsistenteRitmo

    cfg = C.cargar(Path(carpeta) / "config.yaml", {})
    pesos = sorted(glob.glob(str(Path(carpeta) / "modelo_*.pt")))
    if not pesos:
        raise FileNotFoundError(f"No hay pesos (modelo_*.pt) en {carpeta}")
    device = elegir_dispositivo(cfg.entrenamiento.dispositivo)
    modelo = AsistenteRitmo(cfg.modelo)
    modelo.load_state_dict(torch.load(pesos[-1], map_location=device))
    modelo.to(device).eval()

    def f(X):
        with torch.no_grad():
            lg, dv = modelo(torch.from_numpy(np.ascontiguousarray(X[None])).to(device))
            return lg.softmax(-1)[0].cpu().numpy(), modelo.desviacion(dv)[0].cpu().numpy()

    return cfg, f
