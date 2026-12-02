"""Lo que el asistente le muestra al estudiante: tecla, compás, tiempo y tipo de error.

Recomendado: `reporte_hibrido` + `texto_reporte`: estado de la red y ms promediados de la red y la regla
(E11-E14, E21). `reportar_errores` es el reporte original del notebook (lee la desviación de la red en el
inicio de cada tramo 'correcta').

El segundo del error se pasa a tiempo musical con el tempo: pulso = t * BPM / 60. Asume tempo fijo
y que el estudiante toca de corrido (si salta o repite compases la correspondencia se desfasa).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .constantes import CLASES, LA0, NOMBRES_NOTA, RAMAS, UNIDAD_DEV_MS
from .linea_base import predecir_regla
from .metricas import (
    aplicar_emparejamiento,
    avisos,
    avisos_por_nota,
    combinar_ms,
    filtrar_agregadas,
    golpes_emparejados,
    inicios_partitura,
    regla_emparejada,
    reubicar_omitidas,
)

MUY_DESVIADA_MS = 200  # en el texto, a partir de aquí se marca "(muy desviada)"


def nombre_nota(k: int) -> str:
    m = int(k) + LA0
    return f"{NOMBRES_NOTA[m % 12]}{m // 12 - 1}"


def compas_y_tiempo(t_s: float, bpm: float, pulsos_compas: int = 4, resolucion: float | None = None):
    """Segundo -> (compás desde 1, tiempo desde 1 con decimales). Con `resolucion` (en pulsos, p. ej. 0.25 =
    semicorchea) el pulso se redondea ANTES de separar compás y tiempo: así 4.98 no se muestra como "tiempo 5"
    de un compás de 4, sino como tiempo 1 del compás siguiente."""
    pulso = t_s * bpm / 60.0
    if resolucion:
        pulso = round(pulso / resolucion) * resolucion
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


# ---------------------------------------------------------------------------------------------
# Reporte híbrido (E11-E13): la red decide QUÉ pasó con cada nota (correcta, omitida, agregada) y
# la regla mide CUÁNTOS ms en el inicio escrito de la partitura. Usa la misma función `avisos` con
# la que se mide el F1 de avisos: lo que ve el estudiante es exactamente lo que se evaluó.
# ---------------------------------------------------------------------------------------------
@dataclass
class Aviso:
    tipo: str  # omitida | agregada | tarde | temprano
    tecla: int
    paso: int
    t_s: float
    compas: int
    tiempo: float
    ms: float | None = None

    @property
    def nota(self) -> str:
        return nombre_nota(self.tecla)

    def texto(self) -> str:
        if self.tipo == "omitida":
            que = "no se tocó"
        elif self.tipo == "agregada":
            que = "se tocó pero no está en la partitura"
        else:
            que = f"{abs(self.ms):.0f} ms {'tarde' if self.tipo == 'tarde' else 'antes de tiempo'}"
            if abs(self.ms) >= MUY_DESVIADA_MS:
                que += " (muy desviada)"
        return f"tiempo {_tiempo(self.tiempo)} · {self.nota}: {que}"


def _tiempo(x: float) -> str:
    return f"{x:.2f}".rstrip("0").rstrip(".")  # 2 -> "2", 2.5 -> "2.5", 2.25 -> "2.25"


def construir_reporte(
    estado,
    dev_ms,
    bpm: float,
    pulsos_compas: int = 4,
    paso_s: float = 0.04,
    tol_ms: float = 50.0,
    min_pasos: int = 1,
    partitura=None,
    mask_inicio=None,
    por_nota: bool = False,
    filtrar_cercanas: bool = True,
) -> list:
    """Avisos ordenados en el tiempo. `partitura` (T,88): leer la desviación en los inicios escritos (híbrido).
    `mask_inicio`: usar las etiquetas reales (para comparar con lo que de verdad pasó). `por_nota`: un aviso
    como mucho por nota escrita (`metricas.avisos_por_nota`)."""
    out = []
    if por_nota and partitura is not None and mask_inicio is None:
        lista = avisos_por_nota(
            np.asarray(estado), np.asarray(dev_ms), partitura, tol_ms, min_pasos, filtrar_cercanas=filtrar_cercanas
        )
    else:
        lista = avisos(
            np.asarray(estado),
            np.asarray(dev_ms),
            tol_ms,
            mask_inicio=mask_inicio,
            min_pasos=min_pasos,
            partitura=partitura,
        )
    for tipo, k, i in lista:
        t = i * paso_s
        compas, tiempo = compas_y_tiempo(t, bpm, pulsos_compas, resolucion=0.25)
        ms = float(dev_ms[i, k]) if tipo in ("tarde", "temprano") else None
        out.append(Aviso(tipo, int(k), int(i), t, compas, tiempo, ms))
    return sorted(out, key=lambda a: (a.paso, a.tecla))


def reporte_hibrido(
    estado,
    X,
    bpm: float,
    pulsos_compas: int = 4,
    paso_s: float = 0.04,
    tol_ms: float = 50.0,
    min_pasos: int = 1,
    por_nota: bool = True,
    dev_red=None,
    ms: str = "promedio",
    reubicar: str = "amplia",
    emparejar: str = "perdedoras",
    agregadas: str = "emparejado",
) -> list:
    """Reporte recomendado. estado: (T,88) predicho por la red. X: (T,264) entradas.

    dev_red: (T,88) desviación de la red en unidades de 100 ms, leída en los inicios ESCRITOS (la salida
    de una red con ancla en la partitura, o `entrenamiento.predictor_red_en_partitura`).
    ms: de dónde salen los ms (`metricas.combinar_ms`). Por defecto "promedio" de la red y la regla, el
    mejor en E21 (partituras: 0.656 de avisos contra 0.649 con los ms de la regla, y 49 ms contra 62).
    Con ms="regla" no hace falta dev_red (el híbrido de E11-E14).
    reubicar: "estricta" o "amplia" para avisar una nota muy desviada como "tarde"/"temprano" en vez de "no se
    tocó" (`metricas.reubicar_omitidas`). Por defecto "amplia", la mejor en E22 en los dos dominios y en las 3
    semillas (partituras 0.656 -> 0.680; PianoVAM 0.741 -> 0.811 con 96 grabaciones); "no" deja el reporte
    como antes.
    emparejar: "perdedoras" o "conflictos" para que un golpe de audio explique una sola nota escrita de su
    tecla (notas repetidas, `metricas.regla_emparejada`, E23). Por defecto "perdedoras": mejora en las 9
    combinaciones de E23 (partituras 0.680 -> 0.684; PianoVAM 0.811 -> 0.839). "no" deja el reporte como antes.
    agregadas: cómo se decide un aviso "de más" (`metricas.filtrar_agregadas`, E24). Por defecto "emparejado":
    si hay golpe de audio, decide el emparejamiento (libre = nota de más; emparejado = una nota escrita
    corrida); sin golpe, el filtro por distancia de E14. Mejora en los dos dominios (PianoVAM 0.839 -> 0.861).
    "golpe_libre" exige además un golpe libre: mejor en PianoVAM (0.870), peor en partituras (0.684 -> 0.677);
    "radio" deja el filtro de E14.
    Por defecto, un aviso como mucho por nota escrita (E14: precisión 0.60 -> 0.82 en adulto)."""
    _, dev_regla = predecir_regla(X, paso_s, ancla="partitura")
    S = X[:, RAMAS["partitura"]]
    if emparejar != "no":
        dev_regla, conf, perd = regla_emparejada(X[:, RAMAS["audio"]], S, paso_s)
    if ms != "regla" and dev_red is None:
        raise ValueError(f'ms="{ms}" necesita dev_red (los ms de la red); con solo la regla usar ms="regla"')
    dev = combinar_ms(dev_red if dev_red is not None else dev_regla, dev_regla, ms, tol_ms)
    if emparejar != "no":
        dev = aplicar_emparejamiento(dev, dev_regla, conf, perd, emparejar)
    estado, dev = reubicar_omitidas(estado, dev, dev_regla, S, reubicar)
    if agregadas != "radio":
        estado = filtrar_agregadas(estado, golpes_emparejados(X[:, RAMAS["audio"]], S, paso_s), agregadas, partitura=S)
    return construir_reporte(
        estado,
        dev * UNIDAD_DEV_MS,
        bpm,
        pulsos_compas,
        paso_s,
        tol_ms,
        min_pasos,
        partitura=X[:, RAMAS["partitura"]],
        por_nota=por_nota,
        filtrar_cercanas=agregadas in ("radio", "exigir_golpe"),
    )


def resumen(avisos_: list, partitura) -> dict:
    """Conteos para el encabezado del reporte. 'bien' = notas escritas sin aviso de omitida ni de tiempo."""
    escritas = int(inicios_partitura(partitura).sum())
    c = {t: sum(a.tipo == t for a in avisos_) for t in ("omitida", "agregada", "tarde", "temprano")}
    return dict(escritas=escritas, bien=max(0, escritas - c["omitida"] - c["tarde"] - c["temprano"]), **c)


def texto_reporte(avisos_: list, res: dict, bpm: float, pulsos_compas: int = 4, compas_txt: str | None = None) -> str:
    """Texto para el estudiante: resumen y avisos agrupados por compás."""
    fuera = res["tarde"] + res["temprano"]
    lineas = [
        f"Ejercicio a {bpm:.0f} BPM en {compas_txt or f'{pulsos_compas}/4'}. Notas escritas: {res['escritas']}.",
        f"  Bien: {res['bien']} · No tocadas: {res['omitida']} · De más: {res['agregada']} · "
        f"Fuera de tiempo: {fuera} ({res['tarde']} tarde, {res['temprano']} antes)",
    ]
    if not avisos_:
        lineas.append("  ¡Sin errores!")
    for compas in sorted({a.compas for a in avisos_}):
        lineas.append(f"Compás {compas}:")
        lineas += [f"  - {a.texto()}" for a in avisos_ if a.compas == compas]
    return "\n".join(lineas)
