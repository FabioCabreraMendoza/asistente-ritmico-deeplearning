"""Mide qué tan buenos son los detectores simulados, para compararlos con lo publicado.

Referencias (perfil adulto):
  - V2N en PianoVAM: F1 de frame 90.9 % (key hold vs. nota sostenida real).
  - CRNN de ByteDance en MAESTRO: F1 de onset 96.7 % (tolerancia 50 ms).
El perfil 'nino' no tiene referencia: es una suposición y se espera que salga peor.

Uso:
  python scripts/calibrar_detectores.py [--n 10]           # ejercicios sintéticos (perfiles adulto y nino)
  python scripts/calibrar_detectores.py --pianovam --n 8   # notas reales de PianoVAM (perfil pianovam; red)
"""

import argparse

import numpy as np

from asistente.metricas import f1_binario, f1_onsets
from asistente.partitura import notas_a_roll
from asistente.sintetico import PERFILES, grabacion_sintetica


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=10)
    ap.add_argument("--semilla", type=int, default=0)
    ap.add_argument("--pianovam", action="store_true", help="medir sobre MIDI reales de PianoVAM")
    args = ap.parse_args()
    if args.pianovam:
        return calibrar_pianovam(args)
    print(f"{'perfil':8s} {'detector':10s} {'video F1 frame':>15s} {'audio F1 onset':>15s}")
    for perfil in ("adulto", "nino"):
        for det in ("simple", "calibrado"):
            rng = np.random.default_rng(args.semilla)
            fv, fa = [], []
            for i in range(args.n):
                g = grabacion_sintetica(rng, i, perfil=perfil, detector=det)
                frame, onset = notas_a_roll(g["tocadas"], g["T"])
                fv.append(f1_binario(frame > 0, g["V"] > 0.5))
                fa.append(f1_onsets(onset, g["A"]))
            print(f"{perfil:8s} {det:10s} {np.mean(fv):15.3f} {np.mean(fa):15.3f}")
    print("Referencia adulto: video 0.909 (V2N, PianoVAM) | audio 0.967 (CRNN, MAESTRO)")


def calibrar_pianovam(args):
    from asistente import config as C
    from asistente.datos import armar_grabaciones
    from asistente.sintetico import audio_calibrado, video_calibrado

    cfg = C.desde_dict(
        {
            "datos": {"fuente": "pianovam_midi", "n_train": args.n, "n_valid": 0, "n_test": 0, "max_dur_s": 180},
            "simulacion": {"modo": "desde_tocado"},
        }
    )
    G = armar_grabaciones(cfg)["train"]
    print(f"{'perfil':8s} {'video F1 frame':>15s} {'audio F1 onset':>15s}   ({len(G)} grabaciones reales, 180 s)")
    for perfil in ("adulto", "pianovam"):
        fv, fa = [], []
        for g in G:
            rng = np.random.default_rng(args.semilla)
            frame, onset = notas_a_roll(g["tocadas"], g["T"])
            fv.append(f1_binario(frame > 0, video_calibrado(g["tocadas"], g["T"], 0.04, rng, PERFILES[perfil]) > 0.5))
            fa.append(f1_onsets(onset, audio_calibrado(g["tocadas"], g["T"], 0.04, rng, PERFILES[perfil])))
        print(f"{perfil:8s} {np.mean(fv):15.3f} {np.mean(fa):15.3f}")
    print("Referencia: video 0.909 (V2N en PianoVAM) | audio 0.967 (CRNN en MAESTRO)")


if __name__ == "__main__":
    main()
