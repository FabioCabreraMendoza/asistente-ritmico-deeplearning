"""Detectores reales sobre grabaciones de PianoVAM: V2N (video -> 'key hold') y la CRNN de ByteDance
(audio -> inicios, `reg_onset_output`). Guarda sus salidas en `{raiz}/feats/` (las reutiliza E26) y mide
cada detector contra el MIDI real de la grabación:

- video: F1 de cuadro del 'key hold' (umbral 0.5) contra la duración de las notas del MIDI (V2N publica 0.909);
- audio: F1 de inicios con 1 paso (40 ms) de tolerancia (la CRNN publica 0.967 de F1 de onset, en MAESTRO);
- desfase entre audio y video (`pianovam.desfase_av`), en ms (positivo = el audio llega después).

Necesita GPU (V2N tarda ~5 s por segundo de video en CPU) y las variables V2N_REPO y V2N_PESOS (ver la celda
de detectores reales del cuaderno de Colab).

Uso: python scripts/verificar_detectores.py --split test --n 9 --max-dur 180 --raiz <carpeta en Drive>
"""

import argparse
import csv
import time
from pathlib import Path

import numpy as np

from asistente import config as C
from asistente import pianovam
from asistente.metricas import f1_binario, f1_onsets
from asistente.partitura import notas_a_roll


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--split", default="test", choices=["train", "valid", "test"])
    ap.add_argument("--n", type=int, default=9, help="cuántas grabaciones del split")
    ap.add_argument("--max-dur", type=float, default=180.0, help="segundos por grabación (0 = completa)")
    ap.add_argument("--raiz", default="/content/drive/MyDrive/asistente_ritmo", help="carpeta de la caché feats/")
    ap.add_argument("--salida", default="", help="CSV con una fila por grabación (por defecto en la raíz)")
    a = ap.parse_args(argv)
    cambios = {
        "datos.fuente": "pianovam",
        "datos.fuente_eval": "",
        "simulacion.modo": "desde_tocado",
        "datos.max_dur_s": a.max_dur,
        "datos.raiz": a.raiz,
    }
    cfg = C.desde_dict(C.aplicar_cambios(C.leer_yaml("configs/base.yaml"), cambios))
    n = {s: (a.n if s == a.split else 0) for s in ("train", "valid", "test")}
    t0 = time.time()
    grabs = pianovam.grabaciones_reales(cfg, n)[a.split]
    filas = []
    for g in grabs:
        frame, onset = notas_a_roll(g["tocadas"], g["T"], cfg.datos.paso_s)
        fila = dict(
            grabacion=g["id"],
            segundos=round(g["T"] * cfg.datos.paso_s, 1),
            f1_video_key_hold=round(f1_binario(frame > 0.5, g["V"] > 0.5), 4),
            f1_audio_inicios=round(f1_onsets(onset, g["A"], tol_pasos=1), 4),
            desfase_av_ms=pianovam.desfase_av(g["V"], g["A"]) * 40,
        )
        filas.append(fila)
        print(fila)
    if not filas:
        raise SystemExit("No se procesó ninguna grabación")
    media = {
        k: round(float(np.mean([f[k] for f in filas])), 4)
        for k in ("f1_video_key_hold", "f1_audio_inicios", "desfase_av_ms")
    }
    print(f"== {len(filas)} grabaciones de {a.split} en {time.time() - t0:.0f} s | media: {media}")
    salida = Path(a.salida or f"{a.raiz}/detectores_{a.split}.csv")
    with open(salida, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(filas[0]))
        w.writeheader()
        w.writerows(filas)
    print("guardado en", salida)


if __name__ == "__main__":
    main()
