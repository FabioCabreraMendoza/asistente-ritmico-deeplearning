"""Métricas (numpy, sin torch): F1 por celda, error de desviación y F1 de avisos al estudiante."""

from __future__ import annotations

import numpy as np

from .constantes import AGREGADA, CLASES, CORRECTA, OMITIDA, UNIDAD_DEV_MS


def f1_por_clase(y, p, n: int = 4) -> dict:
    y, p = np.asarray(y).ravel(), np.asarray(p).ravel()
    out = {}
    for c in range(n):
        tp = int(((y == c) & (p == c)).sum())
        fp = int(((y != c) & (p == c)).sum())
        fn = int(((y == c) & (p != c)).sum())
        pr = tp / (tp + fp) if tp + fp else 0.0
        rc = tp / (tp + fn) if tp + fn else 0.0
        out[CLASES[c]] = dict(
            f1=(2 * pr * rc / (pr + rc) if pr + rc else 0.0), precision=pr, recall=rc, soporte=tp + fn
        )
    return out


def f1_macro(f1: dict) -> float:
    """Promedio del F1 de correcta, omitida y agregada (sin 'sin nota', que es casi siempre ~1)."""
    return float(np.mean([f1[c]["f1"] for c in CLASES[1:]]))


def mae_ms(dev_pred, dev_real, mask, solo_desde_ms: float = 0.0) -> float:
    """Error absoluto medio de la desviación en ms, solo donde hay nota emparejada. Entradas en 100 ms.
    Con `solo_desde_ms` > 0 se mide solo en notas cuya desviación real es al menos ese valor."""
    m = np.asarray(mask) > 0
    if solo_desde_ms:
        m &= np.abs(np.asarray(dev_real)) * UNIDAD_DEV_MS >= solo_desde_ms
    if not m.any():
        return float("nan")
    return float(np.abs(np.asarray(dev_pred)[m] - np.asarray(dev_real)[m]).mean() * UNIDAD_DEV_MS)


# ---------------------------------------------------------------------------------------------
# Avisos: lo que el estudiante vería. Una métrica por celda premia acertar notas largas; aquí
# cada error cuenta una vez, como en el reporte (tecla + instante).
# ---------------------------------------------------------------------------------------------
TIPOS_AVISO = ("omitida", "agregada", "tarde", "temprano")


def _largo_tramo(estado, i, k):
    c, n = estado[i, k], 1
    while i + n < len(estado) and estado[i + n, k] == c:
        n += 1
    return n


def avisos(estado, dev_ms, tol_ms: float = 50.0, mask_inicio=None, min_pasos: int = 1, partitura=None):
    """Lista de avisos (tipo, tecla, paso) a partir de un mapa de estados (T,88) y desviaciones en ms.

    Omitida/agregada: se avisa en el primer paso de cada tramo de al menos `min_pasos` pasos
    (posprocesado: los tramos de 1-2 pasos suelen ser bordes de notas, no errores). Desviación: en el
    inicio de cada tramo 'correcta' (o en `mask_inicio` si se da, para las etiquetas reales) si
    |dev| >= tol_ms. Con `partitura` (T,88, piano-roll de la partitura; ancla_dev=partitura) la desviación
    predicha se lee en los inicios escritos, salvo si se predice 'omitida' en la mayor parte de la
    duración escrita de esa nota. (No basta con mirar el paso del inicio: si la nota llega tarde, en ese
    paso todavía no se toca y parece omitida.)
    """
    estado = np.asarray(estado)
    out = []
    previo = np.vstack([np.full((1, estado.shape[1]), -1), estado[:-1]])
    inicio = estado != previo
    for i, k in zip(*np.nonzero(inicio & (estado != 0))):
        c = int(estado[i, k])
        if c in (OMITIDA, AGREGADA) and min_pasos > 1 and _largo_tramo(estado, i, k) < min_pasos:
            continue
        if c == OMITIDA:
            out.append(("omitida", int(k), int(i)))
        elif c == AGREGADA:
            out.append(("agregada", int(k), int(i)))
        elif c == CORRECTA and mask_inicio is None and partitura is None and abs(dev_ms[i, k]) >= tol_ms:
            out.append(("tarde" if dev_ms[i, k] > 0 else "temprano", int(k), int(i)))
    if partitura is not None and mask_inicio is None:
        escrito = np.asarray(partitura) > 0.5
        for i, k in zip(*np.nonzero(inicios_partitura(escrito))):
            largo = _largo_tramo(escrito, i, k)
            omitida = (estado[i : i + largo, k] == OMITIDA).mean()
            if omitida < 0.5 and abs(dev_ms[i, k]) >= tol_ms:
                out.append(("tarde" if dev_ms[i, k] > 0 else "temprano", int(k), int(i)))
    if mask_inicio is not None:
        for i, k in zip(*np.nonzero(np.asarray(mask_inicio) > 0)):
            if abs(dev_ms[i, k]) >= tol_ms:
                out.append(("tarde" if dev_ms[i, k] > 0 else "temprano", int(k), int(i)))
    return out


def reanclar_en_partitura(estado, dev, partitura, radio_pasos: int = 8):
    """Lleva la desviación de una red con ancla TOCADA (la pone en el inicio de la nota tocada) al inicio
    ESCRITO, para leerla igual que el híbrido y la regla (E19-E20, red sola contra híbrido).

    Para cada nota escrita (i, k) busca el inicio de tramo 'correcta' predicho en la tecla k más cercano a
    i, a <= `radio_pasos` (el mismo radio de búsqueda que la regla), y copia ahí el valor de la red. Solo
    usa salidas de la red: el estado decide dónde empieza la nota tocada y la cabeza de desviación da los ms.
    Si no hay inicio cerca, queda 0 (sin aviso de tiempo).
    """
    estado = np.asarray(estado)
    escrito = np.asarray(partitura) > 0.5
    previo = np.vstack([np.full((1, estado.shape[1]), -1), estado[:-1]])
    inicios_red = (estado == CORRECTA) & (previo != CORRECTA)
    out = np.zeros_like(np.asarray(dev))
    for i, k in zip(*np.nonzero(inicios_partitura(escrito))):
        a, b = max(0, i - radio_pasos), min(len(estado), i + radio_pasos + 1)
        cand = a + np.nonzero(inicios_red[a:b, k])[0]
        if len(cand):
            out[i, k] = dev[cand[np.argmin(np.abs(cand - i))], k]
    return out


def avisos_por_nota(
    estado,
    dev_ms,
    partitura,
    tol_ms: float = 50.0,
    min_pasos: int = 1,
    union_pasos: int = 2,
    radio_pasos: int = 8,
    filtrar_cercanas: bool = True,
):
    """Avisos por NOTA ESCRITA (lo que ve el estudiante; propuesta tras la demo del reporte).

    - Cada nota de la partitura recibe como mucho un aviso: "omitida" si se predice omitida en la mayor
      parte de su duración escrita; si no, "tarde"/"temprano" si |dev| >= tol_ms en su inicio escrito.
    - "agregada": tramos predichos 'agregada' de la misma tecla separados por <= `union_pasos` se unen en
      uno; se descarta el tramo si cae a <= `radio_pasos` (8 pasos = 320 ms, el radio de búsqueda de la
      regla) de una nota escrita de la misma tecla que sí se tocó: es esa nota desplazada, no una nota de más.
      Con `filtrar_cercanas=False` no se aplica ese filtro: lo reemplaza `filtrar_agregadas` (E24).
    """
    estado = np.asarray(estado)
    escrito = np.asarray(partitura) > 0.5
    T = len(estado)
    out, tocadas = [], {}
    for i, k in zip(*np.nonzero(inicios_partitura(escrito))):
        largo = _largo_tramo(escrito, i, k)
        if (estado[i : i + largo, k] == OMITIDA).mean() >= 0.5:
            out.append(("omitida", int(k), int(i)))
            continue
        tocadas.setdefault(int(k), []).append((int(i), int(i + largo)))
        if abs(dev_ms[i, k]) >= tol_ms:
            out.append(("tarde" if dev_ms[i, k] > 0 else "temprano", int(k), int(i)))
    for k in range(estado.shape[1]):
        agr = np.nonzero(estado[:, k] == AGREGADA)[0]
        if not len(agr):
            continue
        tramos, ini, fin = [], agr[0], agr[0]
        for j in agr[1:]:
            if j - fin <= union_pasos + 1:
                fin = j
            else:
                tramos.append((ini, fin + 1))
                ini = fin = j
        tramos.append((ini, fin + 1))
        for a, b in tramos:
            if b - a < min_pasos:
                continue
            cerca = filtrar_cercanas and any(
                a < f + radio_pasos and i0 - radio_pasos < b for i0, f in tocadas.get(k, [])
            )
            if not cerca and a < T:
                out.append(("agregada", int(k), int(a)))
    return out


def emparejar_avisos(pred: list, real: list, tol_pasos: int = 2) -> dict:
    """Empareja avisos del mismo tipo y tecla a <= tol_pasos. Devuelve P/R/F1 por tipo y global."""
    res, TP, FP, FN = {}, 0, 0, 0
    for tipo in TIPOS_AVISO:
        P = sorted((k, i) for t, k, i in pred if t == tipo)
        R = sorted((k, i) for t, k, i in real if t == tipo)
        usados = np.zeros(len(R), bool)
        por_tecla: dict = {}
        for j, (k, i) in enumerate(R):
            por_tecla.setdefault(k, []).append((i, j))
        tp = 0
        for k, i in P:
            mejor, dmin = None, tol_pasos + 1
            for ir, j in por_tecla.get(k, []):
                d = abs(ir - i)
                if not usados[j] and d < dmin:
                    mejor, dmin = j, d
            if mejor is not None:
                usados[mejor] = True
                tp += 1
        fp, fn = len(P) - tp, len(R) - tp
        pr = tp / (tp + fp) if tp + fp else 0.0
        rc = tp / (tp + fn) if tp + fn else 0.0
        res[tipo] = dict(f1=2 * pr * rc / (pr + rc) if pr + rc else 0.0, precision=pr, recall=rc, soporte=len(R))
        TP, FP, FN = TP + tp, FP + fp, FN + fn
    pr = TP / (TP + FP) if TP + FP else 0.0
    rc = TP / (TP + FN) if TP + FN else 0.0
    res["global"] = dict(f1=2 * pr * rc / (pr + rc) if pr + rc else 0.0, precision=pr, recall=rc, soporte=TP + FN)
    return res


# ---------------------------------------------------------------------------------------------
# Calidad de los detectores (para calibrar el simulador contra lo publicado)
# ---------------------------------------------------------------------------------------------
def inicios_partitura(S) -> np.ndarray:
    """(T,88) booleano: pasos donde empieza una nota en el piano-roll de la partitura."""
    S = np.asarray(S) > 0.5
    return S & ~np.vstack([np.zeros((1, S.shape[1]), bool), S[:-1]])


def f1_binario(y, p) -> float:
    y, p = np.asarray(y).astype(bool), np.asarray(p).astype(bool)
    tp, fp, fn = (y & p).sum(), (~y & p).sum(), (y & ~p).sum()
    return float(2 * tp / (2 * tp + fp + fn)) if tp + fp + fn else 1.0


def picos(A, umbral: float = 0.5):
    """Máximos locales por tecla por encima del umbral -> lista de (tecla, paso)."""
    A = np.asarray(A)
    izq = np.vstack([np.zeros((1, A.shape[1])), A[:-1]])
    der = np.vstack([A[1:], np.zeros((1, A.shape[1]))])
    m = (A >= umbral) & (A >= izq) & (A > der)
    return [(int(k), int(i)) for i, k in zip(*np.nonzero(m))]


def f1_onsets(onset_real, A, tol_pasos: int = 1, umbral: float = 0.5) -> float:
    """F1 de inicios de nota con tolerancia (1 paso de 40 ms ~ la tolerancia estándar de 50 ms)."""
    R = [(int(k), int(i)) for i, k in zip(*np.nonzero(np.asarray(onset_real) > 0))]
    P = picos(A, umbral)
    r = emparejar_avisos([("omitida", k, i) for k, i in P], [("omitida", k, i) for k, i in R], tol_pasos)
    return r["omitida"]["f1"]


def combinar_ms(dev_red, dev_regla, modo: str, tol_ms: float = 50.0, umbral_ms: float = 0.0):
    """Cómo se deciden los ms de cada nota a partir de la red y de la regla (E21). Entradas y salida en
    unidades de 100 ms, leídas en los inicios escritos.

    - regla: los ms de la regla (el híbrido).
    - red: los ms de la red (la red sola).
    - confirmada: los ms de la red, pero solo si la regla también ve una desviación >= tol_ms hacia el
      mismo lado (el audio "confirma"); si no, 0 (sin aviso de tiempo).
    - promedio: la media de los dos.
    - umbral: los ms de la red, pero solo si |red| >= umbral_ms (más exigente que tol_ms para avisar).
    """
    tol = tol_ms / UNIDAD_DEV_MS
    if modo == "regla":
        return dev_regla
    if modo == "red":
        return dev_red
    if modo == "confirmada":
        ok = (np.abs(dev_regla) >= tol) & (np.sign(dev_regla) == np.sign(dev_red))
        return np.where(ok, dev_red, 0.0).astype(np.float32)
    if modo == "promedio":
        return ((dev_red + dev_regla) / 2).astype(np.float32)
    if modo == "umbral":
        return np.where(np.abs(dev_red) >= umbral_ms / UNIDAD_DEV_MS, dev_red, 0.0).astype(np.float32)
    raise ValueError(f"modo de ms desconocido: {modo}")


def reubicar_omitidas(estado, dev, dev_regla, partitura, modo: str = "estricta", radio_pasos: int = 8):
    """Nota muy desviada en vez de "no se tocó" (propuesta de la demo de E21; medido en E22).

    Si el estudiante toca una nota 250-300 ms fuera de lugar, casi no se solapa con su tramo escrito y la red
    la marca como omitida (y a veces la nota tocada como "de más"). Para cada nota escrita predicha omitida
    en la mayor parte de su duración:
    - "estricta": si la regla encontró un pico de audio de esa tecla cerca del inicio escrito (desviación
      distinta de 0) Y la red ve una nota "de más" de esa tecla a <= `radio_pasos` del tramo escrito.
    - "amplia": basta el pico de audio.
    - "no": no cambia nada.
    Si se cumple, la nota pasa a "correcta" en su tramo escrito y su desviación es la que midió la regla:
    el aviso será "tarde" o "temprano" con esos ms, y la nota "de más" cercana deja de avisarse (es la misma
    nota, tocada lejos). En valid de partituras, con una red de 24 tramos, la condición estricta solo se
    cumplió en notas realmente desviadas (15 de 15); la amplia rescata más (28) pero también convierte 6
    omitidas reales. Aun así, en E22 la amplia fue la mejor en todos los casos (y es la del reporte).
    Devuelve copias de (estado, dev). Unidades de dev y dev_regla: las mismas (p. ej. 100 ms).
    """
    if modo == "no":
        return estado, dev
    if modo not in ("estricta", "amplia"):
        raise ValueError(f"modo de reubicación desconocido: {modo}")
    estado, dev = np.array(estado, copy=True), np.array(dev, copy=True)
    escrito = np.asarray(partitura) > 0.5
    T = len(estado)
    for i, k in zip(*np.nonzero(inicios_partitura(escrito))):
        largo = _largo_tramo(escrito, i, k)
        if (estado[i : i + largo, k] == OMITIDA).mean() < 0.5 or dev_regla[i, k] == 0:
            continue
        if modo == "estricta":
            a, b = max(0, i - radio_pasos), min(T, i + largo + radio_pasos)
            if not (estado[a:b, k] == AGREGADA).any():
                continue
        estado[i : i + largo, k] = CORRECTA
        dev[i, k] = dev_regla[i, k]
    return estado, dev


def _emparejar_1d(escritos: list, golpes: list, radio: int) -> dict:
    """Empareja uno a uno inicios escritos y golpes de audio de UNA tecla (listas ordenadas de pasos), a
    <= `radio` pasos, minimizando la distancia total. Como en el tiempo no conviene cruzar parejas, basta
    una tabla (programación dinámica) como la de alinear dos secuencias. Dejar una nota escrita sin golpe
    cuesta radio + 1 (peor que cualquier pareja válida); dejar un golpe sin nota no cuesta (puede ser una
    nota de más). Devuelve {inicio escrito: golpe}."""
    n, m, salto = len(escritos), len(golpes), radio + 1
    c = np.zeros((n + 1, m + 1))
    c[1:, 0] = salto * np.arange(1, n + 1)
    for a in range(1, n + 1):
        for b in range(1, m + 1):
            mejor = min(c[a - 1, b] + salto, c[a, b - 1])
            d = abs(escritos[a - 1] - golpes[b - 1])
            if d <= radio:
                mejor = min(mejor, c[a - 1, b - 1] + d)
            c[a, b] = mejor
    out, a, b = {}, n, m
    while a > 0 and b > 0:
        d = abs(escritos[a - 1] - golpes[b - 1])
        if d <= radio and c[a, b] == c[a - 1, b - 1] + d:
            out[escritos[a - 1]] = golpes[b - 1]
            a, b = a - 1, b - 1
        elif c[a, b] == c[a, b - 1]:
            b -= 1
        else:
            a -= 1
    return out


def regla_emparejada(A, partitura, paso_s: float = 0.04, busqueda_ms: float = 320.0, umbral: float = 0.5):
    """Como la regla (`linea_base.predecir_regla`, ancla en la partitura), pero cada golpe de audio explica
    una sola nota escrita (E23). Devuelve (dev (T,88) en unidades de 100 ms en los inicios escritos,
    conflicto (T,88) bool, perdedora (T,88) bool):
    - conflicto: inicios escritos cuyo golpe más cercano (lo que usa la regla de siempre) también es el más
      cercano de otra nota escrita de la misma tecla;
    - perdedora: de esas, las que se quedaron sin golpe al emparejar uno a uno.
    Fuera de los conflictos, el resultado es el de la regla de siempre.
    """
    A = np.asarray(A)
    escrito = np.asarray(partitura) > 0.5
    T = len(A)
    radio = int(round(busqueda_ms / 1000.0 / paso_s))
    ini = inicios_partitura(escrito)
    por_tecla: dict = {}
    for k, i in picos(A, umbral):
        por_tecla.setdefault(k, []).append(i)
    dev = np.zeros((T, A.shape[1]), np.float32)
    conflicto = np.zeros((T, A.shape[1]), bool)
    perdedora = np.zeros((T, A.shape[1]), bool)
    a_ms = paso_s * 1000.0 / UNIDAD_DEV_MS
    for k in range(A.shape[1]):
        escritos = [int(i) for i in np.nonzero(ini[:, k])[0]]
        golpes = sorted(por_tecla.get(k, []))
        if not escritos or not golpes:
            continue
        cercano = {}
        for i in escritos:
            cand = [j for j in golpes if abs(j - i) <= radio]
            if cand:
                cercano[i] = min(cand, key=lambda j: abs(j - i))
        usados: dict = {}
        for i, j in cercano.items():
            usados.setdefault(j, []).append(i)
        en_conflicto = {i for lista in usados.values() if len(lista) > 1 for i in lista}
        pareja = _emparejar_1d(escritos, golpes, radio)
        for i in escritos:
            j = pareja.get(i) if i in en_conflicto else cercano.get(i)
            if j is not None:
                dev[i, k] = (j - i) * a_ms
            conflicto[i, k] = i in en_conflicto
            perdedora[i, k] = i in en_conflicto and i not in pareja
    return dev, conflicto, perdedora


def aplicar_emparejamiento(dev, dev_emp, conflicto, perdedora, modo: str = "perdedoras"):
    """Corrige los ms combinados con el emparejamiento uno a uno de `regla_emparejada` (E23):
    - "perdedoras": las notas que se quedaron sin golpe de audio pierden sus ms (0: sin aviso de tiempo),
      porque los tomaban prestados de otra nota de la misma tecla;
    - "conflictos": además, toda nota en conflicto usa solo los ms emparejados (sin la red);
    - "no": sin cambios. Devuelve una copia."""
    if modo == "no":
        return dev
    if modo not in ("perdedoras", "conflictos"):
        raise ValueError(f"modo de emparejamiento desconocido: {modo}")
    dev = np.array(dev, copy=True)
    if modo == "conflictos":
        dev[conflicto] = dev_emp[conflicto]
    dev[perdedora] = 0.0
    return dev


def golpes_emparejados(A, partitura, paso_s: float = 0.04, busqueda_ms: float = 320.0, umbral: float = 0.5):
    """Golpes de audio (picos de la rama de audio) marcados según el emparejamiento uno a uno con las notas
    escritas de su tecla (`_emparejar_1d`, E23): 0 = sin golpe, 1 = golpe libre (no explica ninguna nota
    escrita: candidato a nota de más), 2 = golpe emparejado con una nota escrita. Matriz (T,88) int8."""
    A = np.asarray(A)
    ini = inicios_partitura(np.asarray(partitura) > 0.5)
    radio = int(round(busqueda_ms / 1000.0 / paso_s))
    out = np.zeros(A.shape, np.int8)
    por_tecla: dict = {}
    for k, i in picos(A, umbral):
        por_tecla.setdefault(k, []).append(i)
    for k, golpes in por_tecla.items():
        golpes = sorted(golpes)
        out[golpes, k] = 1
        pareja = _emparejar_1d([int(i) for i in np.nonzero(ini[:, k])[0]], golpes, radio)
        out[list(pareja.values()), k] = 2
    return out


def filtrar_agregadas(
    estado, golpes, modo: str = "golpe_libre", ventana: int = 2, partitura=None, radio_pasos: int = 8
):
    """Quita tramos predichos "de más" que el audio no respalda (E24). En PianoVAM, 40 de 44 avisos falsos de
    "de más" no tenían golpe de audio a <= 2 pasos de su inicio, y 129 de 135 aciertos sí.
    - "exigir_golpe": el tramo necesita algún golpe a <= `ventana` pasos de su inicio;
    - "golpe_libre": necesita un golpe LIBRE (que no explique ninguna nota escrita). Un golpe emparejado es
      la nota escrita tocada corrida, no una nota de más. Con este modo, `avisos_por_nota` debe llamarse con
      `filtrar_cercanas=False`: el golpe libre reemplaza al filtro por distancia de E14 (igual con "emparejado");
    - "emparejado": el audio decide solo cuando hay golpe: libre, el tramo se queda (aunque haya una nota
      escrita de la misma tecla cerca); emparejado con una nota escrita, se quita (es esa nota, corrida). Sin
      golpe se aplica aquí el filtro por distancia de E14 (necesita `partitura`): se quita si cae a <=
      `radio_pasos` de una nota escrita de la misma tecla que no se predijo omitida;
    - "radio": sin cambios (el filtro por distancia de E14 queda en `avisos_por_nota`).
    Devuelve una copia (los tramos quitados pasan a "sin nota")."""
    if modo == "radio":
        return estado
    if modo not in ("exigir_golpe", "golpe_libre", "emparejado"):
        raise ValueError(f"modo de agregadas desconocido: {modo}")
    estado = np.array(estado, copy=True)
    T = len(estado)
    valido = (golpes > 0) if modo == "exigir_golpe" else (golpes == 1)
    if modo == "emparejado":
        if partitura is None:
            raise ValueError('el modo "emparejado" necesita la partitura')
        escrito = np.asarray(partitura) > 0.5
        tocadas = {}
        for i, k in zip(*np.nonzero(inicios_partitura(escrito))):
            largo = _largo_tramo(escrito, i, k)
            if (estado[i : i + largo, k] == OMITIDA).mean() < 0.5:
                tocadas.setdefault(int(k), []).append((int(i), int(i + largo)))
    for k in range(estado.shape[1]):
        agr = np.nonzero(estado[:, k] == AGREGADA)[0]
        if not len(agr):
            continue
        cortes = np.nonzero(np.diff(agr) > 1)[0]
        for a, b in zip(np.r_[agr[0], agr[cortes + 1]], np.r_[agr[cortes], agr[-1]] + 1):
            cerca = golpes[max(0, a - ventana) : min(T, a + ventana + 1), k]
            if modo == "emparejado":
                if (cerca == 1).any():
                    continue  # golpe libre: nota de más con respaldo del audio
                if (cerca == 2).any() or any(
                    a < f + radio_pasos and i0 - radio_pasos < b for i0, f in tocadas.get(k, [])
                ):
                    estado[a:b, k] = 0  # es una nota escrita corrida (por el golpe o por la distancia)
            elif not valido[max(0, a - ventana) : min(T, a + ventana + 1), k].any():
                estado[a:b, k] = 0
    return estado
