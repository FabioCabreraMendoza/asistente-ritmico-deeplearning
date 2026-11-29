"""Lo que el asistente le muestra al estudiante: tecla, compás, tiempo y tipo de error.

El segundo del error se pasa a tiempo musical con el tempo: pulso = t * BPM / 60. Asume tempo fijo
y que el estudiante toca de corrido (si salta o repite compases la correspondencia se desfasa).
"""

from __future__ import annotations

import numpy as np

from .constantes import CLASES, LA0, NOMBRES_NOTA


def nombre_nota(k: int) -> str:
    m = int(k) + LA0
    return f"{NOMBRES_NOTA[m % 12]}{m // 12 - 1}"


def compas_y_tiempo(t_s: float, bpm: float, pulsos_compas: int = 4):
    """Segundo -> (compás desde 1, tiempo desde 1 con decimales)."""
    pulso = t_s * bpm / 60.0
    return int(pulso // pulsos_compas) + 1, pulso % pulsos_compas + 1


def reportar_errores(
    estado, dev_ms, inicio_paso: int, bpm: float, paso_s: float = 0.04, tol_ms: float = 50.0, pulsos_compas: int = 4
):
    filas = []
    estado = np.asarray(estado)
    for i, k in zip(*np.nonzero(estado)):
        c = int(estado[i, k])
        if i > 0 and estado[i - 1, k] == c:
            continue  # una nota se avisa una sola vez, en su primer paso
        if c == 1 and abs(dev_ms[i, k]) < tol_ms:
            continue
        t = (inicio_paso + i) * paso_s
        compas, tiempo = compas_y_tiempo(t, bpm, pulsos_compas)
        if c == 1:
            txt = f"{abs(dev_ms[i, k]):.0f} ms {'tarde' if dev_ms[i, k] > 0 else 'temprano'}"
        else:
            txt = CLASES[c]
        filas.append((t, f"compás {compas}, tiempo {tiempo:.1f} ({t:.2f} s) · {nombre_nota(int(k))}: {txt}"))
    return [f for _, f in sorted(filas)]
