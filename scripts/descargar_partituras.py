"""Descarga partituras pedagógicas de piano (MIDI) del Mutopia Project, con su licencia, a datos/partituras/.

Fuente: https://www.mutopiaproject.org (obras de dominio público o con licencia Creative Commons, una por
pieza; la licencia de cada pieza queda en el manifiesto). Los datos NO se suben al repositorio.

Colecciones (repertorio de iniciación y de nivel elemental-intermedio):
  Burgmüller Op. 100 · Czerny Op. 821 y Op. 840 · Schumann Op. 68 · Cuaderno de Anna Magdalena Bach
  (BWV Anh.) · Clementi Op. 36 · Kuhlau Op. 20. (Diabelli Op. 149/163 se excluye: es a cuatro manos.)

Uso: python scripts/descargar_partituras.py [--destino datos/partituras]
"""

import argparse
import csv
import re
import time
import urllib.request
import zipfile
from pathlib import Path

BASE = "https://www.mutopiaproject.org/ftp/"
SEMILLAS = [
    "BurgmullerJFF/O100/",
    "CzernyC/Op_821/",
    "CzernyC/O840/",
    "SchumannR/O68/",
    *[
        f"BachJS/BWVAnh{n}/"
        for n in ("113", "114", "115", "116", "117b", "118", "119", "120", "121", "126", "127", "128", "131")
    ],
    "ClementiM/O36/",
    "KuhlauF/O20/",
]
EXCLUIR = re.compile(r"guitar|xpose|tab", re.I)


def leer(url: str, intentos: int = 3) -> bytes:
    for k in range(intentos):
        try:
            with urllib.request.urlopen(url, timeout=30) as r:
                return r.read()
        except Exception:
            if k == intentos - 1:
                raise
            time.sleep(2**k)
    return b""


def subcarpetas(rel: str) -> list:
    html = leer(BASE + rel).decode("utf-8", "replace")
    return [rel + h for h in re.findall(r'href="([^"?/][^"]*/)"', html)]


def archivos(rel: str) -> list:
    html = leer(BASE + rel).decode("utf-8", "replace")
    return re.findall(r'href="([^"?/][^"/]*\.(?:rdf|mid|zip))"', html)


def campo(rdf: str, nombre: str) -> str:
    m = re.search(rf"<mp:{nombre}>(.*?)</mp:{nombre}>", rdf, re.S)
    return m.group(1).strip() if m else ""


def recorrer(rel: str, profundidad: int = 0):
    """Devuelve las carpetas de pieza (las que tienen un .rdf)."""
    if EXCLUIR.search(rel) or profundidad > 3:
        return []
    fs = archivos(rel)
    if any(f.endswith(".rdf") for f in fs):
        return [(rel, fs)]
    out = []
    for sub in subcarpetas(rel):
        out += recorrer(sub, profundidad + 1)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--destino", default="datos/partituras")
    a = ap.parse_args()
    destino = Path(a.destino)
    (destino / "mutopia").mkdir(parents=True, exist_ok=True)
    filas = []
    for semilla in SEMILLAS:
        for rel, fs in recorrer(semilla):
            rdf = leer(BASE + rel + next(f for f in fs if f.endswith(".rdf"))).decode("utf-8", "replace")
            if "piano" not in campo(rdf, "for").lower():
                continue
            mid = campo(rdf, "midFile")
            carpeta = destino / "mutopia" / rel
            carpeta.mkdir(parents=True, exist_ok=True)
            datos = leer(BASE + rel + mid)
            if mid.endswith(".zip"):  # varias partes: se guardan todas
                (carpeta / mid).write_bytes(datos)
                with zipfile.ZipFile(carpeta / mid) as z:
                    nombres = [n for n in z.namelist() if n.lower().endswith(".mid")]
                    for n in nombres:
                        (carpeta / Path(n).name).write_bytes(z.read(n))
                mids = [Path(n).name for n in sorted(nombres)]
            else:
                (carpeta / mid).write_bytes(datos)
                mids = [mid]
            for k, m in enumerate(mids):
                filas.append(
                    dict(
                        id=rel.rstrip("/") + (f"#{k + 1}" if len(mids) > 1 else ""),
                        coleccion="/".join(rel.split("/")[:2]),
                        titulo=campo(rdf, "title"),
                        compositor=campo(rdf, "composer"),
                        licencia=campo(rdf, "licence"),
                        archivo=str((carpeta / m).relative_to(destino)),
                    )
                )
            print(f"{rel}: {len(mids)} MIDI · {campo(rdf, 'licence')}")
            time.sleep(0.2)
    with open(destino / "manifiesto.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(filas[0]))
        w.writeheader()
        w.writerows(filas)
    print(f"{len(filas)} MIDI en {destino}/manifiesto.csv")


if __name__ == "__main__":
    main()
