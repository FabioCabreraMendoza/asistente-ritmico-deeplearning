"""Une al registro del repositorio las filas de otro registro (p. ej. el de Drive tras correr en Colab).

Una fila se considera repetida si coinciden fecha, experimento, variante, semilla y commit.
Uso: python scripts/unir_registros.py ruta/al/experimentos_colab.csv [--registro registro/experimentos.csv]
"""

import argparse

from asistente.registro import anotar, leer

CLAVE = ("fecha", "experimento", "variante", "semilla", "commit")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("externo")
    ap.add_argument("--registro", default="registro/experimentos.csv")
    a = ap.parse_args()
    ya = {tuple(f.get(k, "") for k in CLAVE) for f in leer(a.registro)}
    nuevas = [f for f in leer(a.externo) if tuple(f.get(k, "") for k in CLAVE) not in ya]
    for f in nuevas:
        anotar(a.registro, {k: v for k, v in f.items() if v is not None})
    print(f"{len(nuevas)} filas nuevas agregadas a {a.registro}")


if __name__ == "__main__":
    main()
