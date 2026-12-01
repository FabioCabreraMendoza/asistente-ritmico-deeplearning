"""Demo para la defensa: lo que el asistente le dice al estudiante frente a lo que realmente pasó.

Entrena la red con la configuración recomendada (híbrido A, partituras reales de iniciación), toma un tramo
de valid (obra no vista) tocado por un estudiante simulado del perfil niño y escribe los dos reportes, con
la comparación, en docs/ejemplo_reporte.md. La partitura es real; el estudiante y los detectores son
simulados: sirve para mostrar el formato y el tipo de aciertos y errores, no como resultado.
Requiere: python scripts/descargar_partituras.py

Uso:
  python scripts/demo_reporte.py                      # entrena (~5 min en CPU) y guarda el modelo
  python scripts/demo_reporte.py --cargar             # reutiliza resultados/demo_modelo.pt
"""

import argparse
from pathlib import Path

import numpy as np
import torch

from asistente import config as C
from asistente.constantes import RAMAS, UNIDAD_DEV_MS
from asistente.datos import Ventanas, armar_grabaciones
from asistente.entrenamiento import elegir_dispositivo, entrenar, predictor_red
from asistente.metricas import emparejar_avisos
from asistente.modelo import AsistenteRitmo
from asistente.registro import commit_actual
from asistente.reporte import construir_reporte, reporte_hibrido, resumen, texto_reporte

MODELO = Path("resultados/demo_modelo.pt")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epocas", type=int, default=40)
    ap.add_argument("--cargar", action="store_true", help="usar el modelo guardado en vez de entrenar")
    ap.add_argument("--grabacion", type=int, default=0, help="índice del ejercicio de valid")
    ap.add_argument("--salida", default="docs/ejemplo_reporte.md")
    a = ap.parse_args()

    cfg = C.cargar("configs/recomendado.yaml", {"datos.n_train": 24, "entrenamiento.epocas": a.epocas})
    splits = armar_grabaciones(cfg)
    dev = elegir_dispositivo(cfg.entrenamiento.dispositivo)
    if a.cargar and MODELO.exists():
        modelo = AsistenteRitmo(cfg.modelo).to(dev)
        modelo.load_state_dict(torch.load(MODELO, map_location=dev))
        pred = predictor_red(modelo, cfg, dev)
    else:
        pred, _, info = entrenar(cfg, splits)
        MODELO.parent.mkdir(exist_ok=True)
        torch.save(info["modelo"].state_dict(), MODELO)

    g = splits["valid"][a.grabacion]
    ds = Ventanas(splits["valid"], cfg, False, semilla=1000 + cfg.datos.semilla_datos)
    X, est, dv, m = ds.datos[a.grabacion]
    S = X[:, RAMAS["partitura"]]
    ev, tol, minp = cfg.evaluacion, cfg.evaluacion.tol_ms, cfg.evaluacion.min_pasos_aviso
    estado, _ = pred(X)

    dicho = reporte_hibrido(estado, X, g["bpm"], g["compas"], cfg.datos.paso_s, tol, minp)
    real = construir_reporte(est, dv * UNIDAD_DEV_MS, g["bpm"], g["compas"], cfg.datos.paso_s, tol, mask_inicio=m)
    cmp = emparejar_avisos(
        [(x.tipo, x.tecla, x.paso) for x in dicho], [(x.tipo, x.tecla, x.paso) for x in real], ev.tol_evento_pasos
    )
    g_ = cmp["global"]
    aciertos = round(g_["recall"] * len(real))

    cifra = g.get("compas_txt")
    txt_dicho = texto_reporte(dicho, resumen(dicho, S), g["bpm"], g["compas"], cifra)
    txt_real = texto_reporte(real, resumen(real, S), g["bpm"], g["compas"], cifra)
    md = f"""# Ejemplo de reporte para el estudiante

Generado por `python scripts/demo_reporte.py` (commit `{commit_actual()[0]}`). Tramo de valid de una
**partitura real de iniciación** ({g.get("obra", g["id"])}, {g.get("licencia", "-")}; obra no vista en
entrenamiento), tocada por un **estudiante simulado** (perfil niño) a {g["bpm"]:.0f} pulsos por minuto en
{g.get("compas_txt", str(g["compas"]) + "/4")}. Modelo: híbrido A con avisos por nota escrita
(`configs/recomendado.yaml`, 24 tramos de entrenamiento y {a.epocas} épocas; la red decide qué pasó con cada
nota y la regla mide los ms en el inicio escrito).

**Este ejercicio:** {len(dicho)} avisos del asistente y {len(real)} errores reales. Coinciden {aciertos}
(precisión {g_["precision"]:.2f}, recall {g_["recall"]:.2f}, F1 {g_["f1"]:.2f}; mismo tipo, misma tecla y ±80 ms).
Es un solo tramo: la cifra confiable es el F1 de avisos por nota promediado de E15 (0.622 ± 0.001).

## Lo que el asistente le dice al estudiante

```
{txt_dicho}
```

## Lo que realmente pasó (etiquetas de la simulación)

```
{txt_real}
```
"""
    Path(a.salida).write_text(md, encoding="utf-8")
    print(md)


if __name__ == "__main__":
    np.set_printoptions(precision=2)
    main()
