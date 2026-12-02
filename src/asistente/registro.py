"""Registro de experimentos: una fila por corrida en un CSV, con el commit y la configuración.

Así cualquier número de la bitácora se puede repetir: mismo commit + mismo YAML + misma semilla.
"""

from __future__ import annotations

import csv
import fcntl
import json
import subprocess
from pathlib import Path


def commit_actual() -> tuple[str, bool]:
    """(hash corto, hay cambios sin commit en el código). Si no hay git (Colab sin clonar) -> ('sin-git', True)."""
    try:
        h = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"], text=True, stderr=subprocess.DEVNULL
        ).strip()
        sucio = subprocess.check_output(
            ["git", "status", "--porcelain", "--", "src", "configs", "scripts"], text=True, stderr=subprocess.DEVNULL
        ).strip()
        return h, bool(sucio)
    except (subprocess.CalledProcessError, FileNotFoundError):
        return "sin-git", True


def anotar(ruta_csv: str | Path, fila: dict):
    """Agrega una fila. Si aparecen columnas nuevas, reescribe el archivo con la unión de columnas.
    Usa un candado de archivo para que dos barridos en paralelo no se pisen filas."""
    ruta_csv = Path(ruta_csv)
    ruta_csv.parent.mkdir(parents=True, exist_ok=True)
    with open(ruta_csv.with_suffix(".lock"), "w") as candado:
        fcntl.flock(candado, fcntl.LOCK_EX)
        _anotar(ruta_csv, fila)


def _anotar(ruta_csv: Path, fila: dict):
    filas = leer(ruta_csv)
    filas.append(
        {k: (json.dumps(v, ensure_ascii=False) if isinstance(v, (dict, list, tuple)) else v) for k, v in fila.items()}
    )
    columnas: list = []
    for f in filas:
        columnas += [c for c in f if c not in columnas]
    with open(ruta_csv, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=columnas)
        w.writeheader()
        w.writerows(filas)


def leer(ruta_csv: str | Path) -> list:
    ruta_csv = Path(ruta_csv)
    if not ruta_csv.exists():
        return []
    with open(ruta_csv, newline="", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))
