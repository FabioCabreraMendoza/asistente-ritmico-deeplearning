"""Tabla de resultados por experimento (media ± desviación entre semillas) a partir del registro CSV.

Uso: python -m asistente.resumen E00_lineas_base --salida docs/resultados/E00_lineas_base.md
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from .registro import leer

COLUMNAS = [
    ("valid_f1_macro", "F1 macro", 3),
    ("valid_f1_correcta", "F1 correcta", 3),
    ("valid_f1_omitida", "F1 omitida", 3),
    ("valid_f1_agregada", "F1 agregada", 3),
    ("valid_f1_avisos", "F1 avisos", 3),
    ("valid_mae_desv_ms", "MAE desviadas (ms)", 1),
    ("valid_mae_ms", "MAE todas (ms)", 1),
]

# E19-E20: la red sola contra el híbrido, medidos igual (avisos por nota escrita, etiquetas en el inicio escrito).
# En la fila de la regla, sus avisos por nota están en valid_nota_*.
COLUMNAS_RED_HIBRIDO = [
    ("valid_f1_macro", "F1 macro", 3),
    ("valid_red_nota_f1_avisos", "Avisos red sola", 3),
    ("valid_hibrido_nota_f1_avisos", "Avisos híbrido", 3),
    ("valid_nota_f1_avisos", "Avisos regla", 3),
    ("valid_red_nota_prec_avisos", "Precisión red", 2),
    ("valid_red_nota_rec_avisos", "Recall red", 2),
    ("valid_hibrido_nota_prec_avisos", "Precisión híbrido", 2),
    ("valid_hibrido_nota_rec_avisos", "Recall híbrido", 2),
    ("valid_red_nota_f1_aviso_tarde", "Tarde red", 3),
    ("valid_hibrido_nota_f1_aviso_tarde", "Tarde híbrido", 3),
    ("valid_red_nota_f1_aviso_temprano", "Temprano red", 3),
    ("valid_hibrido_nota_f1_aviso_temprano", "Temprano híbrido", 3),
    ("valid_red_nota_mae_desv_ms", "ms red (desviadas)", 1),
    ("valid_hibrido_nota_mae_desv_ms", "ms híbrido = regla (desviadas)", 1),
]


# E21: estrategias para decidir los ms y los avisos con la misma red (asistente.reevaluar).
def columnas_estrategias(nombres, extra=()) -> list:
    return (
        [("valid_f1_macro", "F1 macro", 3)]
        + [(f"valid_{e}_f1_avisos", f"Avisos {e}", 3) for e in nombres]
        + [(f"valid_{e}_prec_avisos", f"Precisión {e}", 2) for e in nombres]
        + [(f"valid_{e}_rec_avisos", f"Recall {e}", 2) for e in nombres]
        + [(f"valid_{e}_{k}", f"{t} {e}", 3) for k, t in extra for e in nombres]
        + [(f"valid_{e}_mae_desv_ms", f"ms {e}", 1) for e in nombres]
    )


ESTRATEGIAS = ("regla", "red", "confirmada", "promedio", "umbral_75", "umbral_100")
COLUMNAS_ESTRATEGIAS = columnas_estrategias(ESTRATEGIAS)
# E22: nota muy desviada en vez de "no se tocó" (metricas.reubicar_omitidas)
REUBICAR = ("promedio", "promedio_estricta", "promedio_amplia")
COLUMNAS_REUBICAR = columnas_estrategias(
    REUBICAR, extra=[("f1_aviso_omitida", "No tocada"), ("f1_aviso_tarde", "Tarde"), ("f1_aviso_temprano", "Antes")]
)
# E23: notas repetidas de la misma tecla (metricas.regla_emparejada)
EMPAREJAR = ("promedio_amplia", "perdedoras", "conflictos")
COLUMNAS_EMPAREJAR = columnas_estrategias(
    EMPAREJAR, extra=[("f1_aviso_omitida", "No tocada"), ("f1_aviso_tarde", "Tarde"), ("f1_aviso_temprano", "Antes")]
)
# E24: avisos "de más" con respaldo del audio (metricas.filtrar_agregadas)
AGREGADAS = ("e23", "exigir_golpe", "golpe_libre", "emparejado")
COLUMNAS_AGREGADAS = columnas_estrategias(AGREGADAS, extra=[("f1_aviso_agregada", "De más")])
# E25: test al cierre del hito (las mismas redes, cada etapa de E11 a E24)
ETAPAS_TEST = ("regla", "hibrido", "red", "e21", "e22", "e23", "final", "golpe_libre")
COLUMNAS_TEST = (
    [("test_f1_macro", "F1 macro de la red", 3), ("test_n_grabaciones", "Grabaciones", 0)]
    + [(f"test_{e}_f1_avisos", f"Avisos {e}", 3) for e in ETAPAS_TEST]
    + [(f"test_{e}_prec_avisos", f"Precisión {e}", 2) for e in ("hibrido", "final")]
    + [(f"test_{e}_rec_avisos", f"Recall {e}", 2) for e in ("hibrido", "final")]
    + [
        (f"test_final_f1_aviso_{t}", f"Final: {n}", 3)
        for t, n in (("omitida", "no tocada"), ("agregada", "de más"), ("tarde", "tarde"), ("temprano", "antes"))
    ]
    + [(f"test_{e}_mae_desv_ms", f"ms {e}", 1) for e in ("regla", "red", "final")]
)
# E26: test con los detectores reales (V2N y la CRNN)
ETAPAS_REALES = ("regla", "hibrido", "red", "final", "golpe_libre")
COLUMNAS_REALES = (
    [("test_f1_macro", "F1 macro de la red", 3), ("test_n_grabaciones", "Grabaciones", 0)]
    + [(f"test_{e}_f1_avisos", f"Avisos {e}", 3) for e in ETAPAS_REALES]
    + [(f"test_final_{k}", f"Final: {n}", 2) for k, n in (("prec_avisos", "precisión"), ("rec_avisos", "recall"))]
    + [
        (f"test_final_f1_aviso_{t}", f"Final: {n}", 3)
        for t, n in (("omitida", "no tocada"), ("agregada", "de más"), ("tarde", "tarde"), ("temprano", "antes"))
    ]
    + [(f"test_{e}_mae_desv_ms", f"ms {e}", 1) for e in ("regla", "final")]
)
# E27: afinar con salidas reales (reevaluación en valid real)
COLUMNAS_VALID_REALES = [(k.replace("test_", "valid_"), n, d) for k, n, d in COLUMNAS_REALES]
TABLAS = {
    "general": COLUMNAS,
    "valid_reales": COLUMNAS_VALID_REALES,
    "reales": COLUMNAS_REALES,
    "test": COLUMNAS_TEST,
    "agregadas": COLUMNAS_AGREGADAS,
    "emparejar": COLUMNAS_EMPAREJAR,
    "red_vs_hibrido": COLUMNAS_RED_HIBRIDO,
    "estrategias": COLUMNAS_ESTRATEGIAS,
    "reubicar": COLUMNAS_REUBICAR,
}


def tabla(filas: list, columnas=COLUMNAS) -> str:
    """Agrupa por variante (orden de aparición). Si una (variante, semilla) se repite, gana la última."""
    ultimas: dict = {}
    for f in filas:
        ultimas[(f["variante"], f["semilla"])] = f
    variantes: dict = {}
    for (v, _), f in ultimas.items():
        variantes.setdefault(v, []).append(f)
    enc = ["variante", "semillas", *[c[1] for c in columnas], "parámetros", "commit"]
    lineas = ["| " + " | ".join(enc) + " |", "|" + "---|" * len(enc)]
    for v, fs in variantes.items():
        celdas = [v, str(len(fs))]
        for clave, _, dec in columnas:
            x = np.array([float(f[clave]) for f in fs if f.get(clave) not in (None, "", "nan")])
            if len(x) == 0:
                celdas.append("-")
            elif len(x) == 1:
                celdas.append(f"{x[0]:.{dec}f}")
            else:
                celdas.append(f"{x.mean():.{dec}f} ± {x.std(ddof=1):.{dec}f}")
        celdas += [fs[0].get("parametros", "-"), ",".join(sorted({f.get("commit", "?") for f in fs}))]
        lineas.append("| " + " | ".join(celdas) + " |")
    return "\n".join(lineas)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("experimento")
    ap.add_argument("--registro", default="registro/experimentos.csv")
    ap.add_argument("--salida")
    ap.add_argument("--dispositivo", help="solo filas de este dispositivo (cpu | cuda)")
    ap.add_argument("--columnas", choices=sorted(TABLAS), default="general", help="qué columnas mostrar")
    a = ap.parse_args(argv)
    filas = [f for f in leer(a.registro) if f["experimento"] == a.experimento]
    if a.dispositivo:
        filas = [f for f in filas if f.get("dispositivo", "").startswith(a.dispositivo)]
    if not filas:
        raise SystemExit(f"No hay filas de {a.experimento} en {a.registro}")
    t = tabla(filas, TABLAS[a.columnas])
    print(t)
    if a.salida:
        Path(a.salida).parent.mkdir(parents=True, exist_ok=True)
        conjunto = "test" if any(k.startswith("test_") for k, _, _ in TABLAS[a.columnas]) else "valid"
        Path(a.salida).write_text(
            f"# {a.experimento}\n\nGenerado por `python -m asistente.resumen`. Media ± desviación "
            f"estándar entre semillas, conjunto {conjunto}.\n\n{t}\n",
            encoding="utf-8",
        )


if __name__ == "__main__":
    main()
