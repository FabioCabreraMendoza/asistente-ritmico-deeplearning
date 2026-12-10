"""Diagrama de la arquitectura actual (para el informe y la defensa): docs/arquitectura.png.

python scripts/diagrama_arquitectura.py [--salida docs/arquitectura.png]
"""

from __future__ import annotations

import argparse

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch  # noqa: E402

TINTA, GRIS, CONG, CONG_BORDE, BLANCO = "#111216", "#5b5e66", "#e8edf6", "#8a94a6", "#ffffff"
AVISOS = {"no se tocó": "#d62728", "de más": "#ff7f0e", "tarde": "#1f77b4", "antes": "#9467bd"}


def caja(ax, x, y, w, h, titulo, lineas, fondo=BLANCO, borde=GRIS, tinta=TINTA, etiqueta=None, tam=10.5):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.008,rounding_size=0.012", fc=fondo, ec=borde,
                                lw=1.4))  # fmt: skip
    ax.text(x + 0.012, y + h - 0.022, titulo, fontsize=tam + 1.5, fontweight="bold", color=tinta, va="top")
    for i, linea in enumerate(lineas):
        ax.text(x + 0.012, y + h - 0.062 - i * 0.034, linea, fontsize=tam - 1, color=tinta, va="top")
    if etiqueta:
        ax.text(x + w - 0.01, y + h - 0.022, etiqueta, fontsize=tam - 2, color=tinta, va="top", ha="right",
                bbox=dict(boxstyle="round,pad=0.25", fc="none", ec=tinta, lw=0.8))  # fmt: skip


def flecha(ax, a, b, color=GRIS):
    ax.add_patch(FancyArrowPatch(a, b, arrowstyle="-|>", mutation_scale=14, lw=1.4, color=color,
                                 shrinkA=2, shrinkB=2))  # fmt: skip


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--salida", default="docs/arquitectura.png")
    a = ap.parse_args(argv)

    fig = plt.figure(figsize=(16, 9), dpi=200)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 1.6)
    ax.set_ylim(0, 0.9)
    ax.axis("off")
    ax.text(0.03, 0.865, "Asistente de ritmo para piano: arquitectura", fontsize=20, fontweight="bold", color=TINTA,
            va="top")  # fmt: skip
    ax.text(0.03, 0.822, "Discriminativa: clasifica cada tecla y mide su desviación. Reloj común de 40 ms; el "
            "metrónomo marca 0 s.", fontsize=12, color=GRIS, va="top")  # fmt: skip

    # 1. Entradas y detectores
    ax.text(0.03, 0.765, "Entradas", fontsize=12, fontweight="bold", color=GRIS)
    ys = [0.585, 0.395, 0.205]
    entradas = [
        ("Video del teclado", ["cámara cenital, 25 cuadros/s", "enderezado a 800 × 144, gris"]),
        ("Audio", ["micrófono, 16 kHz", "log-mel 229 bandas"]),
        ("Partitura", ["MIDI o MusicXML + BPM", "del ejercicio"]),
    ]
    for y, (t, ls) in zip(ys, entradas, strict=True):
        caja(ax, 0.03, y, 0.25, 0.15, t, ls)
    det = [
        ("V2N (ISMIR 2026)", ["ResNet-18 + conv + BiLSTM, 28.2 M", "entrenado con PianoVAM",
                              "salida: tecla hundida (88)"], "congelado"),
        ("CRNN de ByteDance", ["conv + biGRU, 20.2 M", "entrenada con MAESTRO",
                               "salida: inicios de nota (88)"], "congelada"),
        ("Piano-roll", ["88 teclas × pasos de 40 ms", "sin modelo: ya es una señal", "limpia (88)"], None),
    ]  # fmt: skip
    for y, (t, ls, e) in zip(ys, det, strict=True):
        if e:
            caja(ax, 0.33, y, 0.29, 0.15, t, ls, fondo=CONG, borde=CONG_BORDE, etiqueta=e)
        else:
            caja(ax, 0.33, y, 0.29, 0.15, t, ls)
        flecha(ax, (0.28, y + 0.075), (0.33, y + 0.075))
    ax.text(0.03, 0.175, "Audio: de 100 a 25 pasos/s con el máximo de cada 4 pasos (no se pierde ningún inicio)",
            fontsize=9.5, color=GRIS, va="top")  # fmt: skip

    # 2. Rejilla y ventana
    caja(ax, 0.68, 0.36, 0.2, 0.23, "Ventana", ["50 pasos = 2 s", "cada 1 s", "", "X: 50 × 264", "(88 + 88 + 88)"])
    for y in ys:
        flecha(ax, (0.62, y + 0.075), (0.68, 0.47))

    # 3. Nuestra red (lo que se entrena)
    caja(ax, 0.94, 0.3, 0.27, 0.35, "Nuestra red", ["LayerNorm", "Linear 264 → 256 + ReLU + Dropout 0.2",
                                                       "GRU bidireccional, 256 por sentido", "dos cabezas por tecla",
                                                       "", "1.08 M parámetros", "pérdida: entropía cruzada con pesos",
                                                       "por clase + smooth L1 de los ms"],
         fondo=TINTA, borde=TINTA, tinta=BLANCO, etiqueta="se entrena")  # fmt: skip
    flecha(ax, (0.88, 0.47), (0.94, 0.47))

    # 4. Salidas
    caja(ax, 1.27, 0.53, 0.3, 0.125, "Cabeza 1: estado (50, 88, 4)", ["sin nota · correcta · omitida · agregada"])
    caja(ax, 1.27, 0.385, 0.3, 0.12, "Cabeza 2: desviación (50, 88)", ["ms antes (−) o después (+)"])
    flecha(ax, (1.21, 0.55), (1.27, 0.59))
    flecha(ax, (1.21, 0.44), (1.27, 0.445))

    caja(ax, 1.27, 0.165, 0.3, 0.195, "Posprocesado y reporte",
         ["ms: promedio de la red y la regla", "reubica notas muy corridas,", "empareja notas repetidas",
          "pulso = t × BPM / 60 → compás y tiempo"])  # fmt: skip
    flecha(ax, (1.42, 0.385), (1.42, 0.36))
    ax.text(1.27, 0.14, "«Compás 5, tiempo 2 · Re4: 120 ms tarde»", fontsize=11, color=TINTA, va="top",
            style="italic")  # fmt: skip
    for x, (n, c) in zip([1.28, 1.39, 1.47, 1.535], AVISOS.items(), strict=True):
        ax.add_patch(plt.Circle((x, 0.085), 0.008, fc="none", ec=c, lw=2.2))
        ax.text(x + 0.014, 0.085, n, fontsize=9, color=TINTA, va="center")

    # Transfer learning
    ax.text(0.68, 0.205, "Transfer learning", fontsize=12, fontweight="bold", color=TINTA, va="top")
    tl = ["Etapa 1: V2N y la CRNN congelados como extractores; sus salidas se guardan y",
          "solo se entrena nuestra red (lr 1e-3).",
          "Etapa 2 (E27): nuestra red se afina con las salidas reales de los detectores (lr 1e-4);",
          "gana a entrenarla desde cero. Los detectores no se afinan: ya rinden lo publicado."]  # fmt: skip
    for i, t in enumerate(tl):
        ax.text(0.68, 0.165 - i * 0.03, t, fontsize=10, color=TINTA, va="top")
    ax.add_patch(FancyBboxPatch((0.03, 0.022), 0.022, 0.022, boxstyle="round,pad=0.002", fc=CONG, ec=CONG_BORDE))
    ax.text(0.06, 0.033, "preentrenado y congelado", fontsize=10, color=TINTA, va="center")
    ax.add_patch(FancyBboxPatch((0.25, 0.022), 0.022, 0.022, boxstyle="round,pad=0.002", fc=TINTA, ec=TINTA))
    ax.text(0.28, 0.033, "se entrena (nuestro)", fontsize=10, color=TINTA, va="center")
    ax.text(0.68, 0.033, "Resultado final (test, 9 grabaciones de PianoVAM, detectores reales): F1 de avisos 0.902 "
            "(regla sola 0.489), 43 ms", fontsize=10, color=GRIS, va="center")  # fmt: skip

    fig.savefig(a.salida, facecolor="white")
    print(f"diagrama en {a.salida}")


if __name__ == "__main__":
    main()
