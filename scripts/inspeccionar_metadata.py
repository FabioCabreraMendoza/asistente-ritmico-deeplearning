"""Imprime la estructura de metadata.json de PianoVAM (sin nombres de pianistas).

Uso: python scripts/inspeccionar_metadata.py [ruta/a/metadata.json]
Sin ruta, lo descarga de Hugging Face (PianoVAM/PianoVAM_v1, CC BY-NC 4.0).
"""

import json
import sys

from asistente.pianovam import ESQUINAS, entradas_metadata, leer_metadata, resumen_metadata, split_y_esquinas


def main():
    if len(sys.argv) > 1:
        with open(sys.argv[1], encoding="utf-8") as f:
            meta = json.load(f)
    else:
        meta = leer_metadata()
    E = entradas_metadata(meta)
    print(f"{len(E)} grabaciones | campos: {sorted(E[0])}")
    for k, v in resumen_metadata(meta).items():
        print(f"  {k}: {v}")
    e = E[0]
    print("Ejemplo:", {k: e[k] for k in ("record_time", "split", "P1_skill", *ESQUINAS)})
    print("Esquinas convertidas:", split_y_esquinas(meta, e["record_time"]))


if __name__ == "__main__":
    main()
