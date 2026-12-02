"""Línea base SIN aprendizaje: reglas fijas sobre las mismas tres entradas.

Sirve para responder "¿para qué una red?": si la GRU no supera a estas reglas, no aporta nada.

- Estado: video > umbral y partitura -> correcta; solo partitura -> omitida; solo video -> agregada.
- Desviación: para cada inicio en la partitura se busca el pico de audio más cercano en la misma
  tecla (hasta `busqueda_ms`) y se mide la diferencia; se escribe en el paso del pico (el inicio
  tocado) o, con ancla="partitura", en el inicio escrito: donde está la etiqueta real en cada caso.
"""

from __future__ import annotations

import numpy as np

from .constantes import AGREGADA, CORRECTA, OMITIDA, RAMAS, UNIDAD_DEV_MS
from .metricas import picos


def predecir_regla(X, paso_s: float = 0.04, umbral: float = 0.5, busqueda_ms: float = 320.0, ancla: str = "tocado"):
    """X: (T, 264) -> estado (T,88) entero, dev (T,88) en unidades de 100 ms."""
    V, A, S = X[:, RAMAS["video"]], X[:, RAMAS["audio"]], X[:, RAMAS["partitura"]]
    tocado, escrito = V > umbral, S > 0.5
    estado = np.zeros(V.shape, np.int64)
    estado[tocado & escrito] = CORRECTA
    estado[~tocado & escrito] = OMITIDA
    estado[tocado & ~escrito] = AGREGADA

    dev = np.zeros(V.shape, np.float32)
    previo = np.vstack([np.zeros((1, S.shape[1]), bool), escrito[:-1]])
    inicios_partitura = escrito & ~previo
    picos_por_tecla: dict = {}
    for k, i in picos(A, umbral):
        picos_por_tecla.setdefault(k, []).append(i)
    radio = int(round(busqueda_ms / 1000.0 / paso_s))
    for i, k in zip(*np.nonzero(inicios_partitura)):
        cand = [j for j in picos_por_tecla.get(int(k), []) if abs(j - i) <= radio]
        if cand:
            j = min(cand, key=lambda j: abs(j - i))
            dev[j if ancla == "tocado" else i, k] = (j - i) * paso_s * 1000.0 / UNIDAD_DEV_MS
    return estado, dev
