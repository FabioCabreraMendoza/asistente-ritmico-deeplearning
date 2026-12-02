"""Demo para la defensa: lo que el asistente le dice al estudiante frente a lo que realmente pasó.

Entrena la red con la configuración recomendada (estado de la red y ms promediados de la red y la regla,
E21; partituras reales de iniciación), toma un tramo
de valid (obra no vista) tocado por un estudiante simulado del perfil niño y escribe los dos reportes, con
la comparación, en docs/ejemplo_reporte.md. La partitura es real; el estudiante y los detectores son
simulados: sirve para mostrar el formato y el tipo de aciertos y errores, no como resultado.
Requiere: python scripts/descargar_partituras.py

Uso:
  python scripts/demo_reporte.py                      # entrena (~5 min en CPU) y guarda el modelo
  python scripts/demo_reporte.py --cargar             # reutiliza resultados/demo_modelo.pt
  python scripts/demo_reporte.py --modelo resultados/E19_red_sola_partituras/partituras_112/s1
                                                      # una red ya entrenada (--guardar-modelo), sin entrenar:
                                                      # la de 112 tramos es la que se entregaría (E19-E21)
"""

import argparse
from pathlib import Path

import numpy as np
import torch
import yaml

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
    ap.add_argument("--modelo", help="carpeta de una corrida guardada (config.yaml + modelo_*.pt)")
    ap.add_argument("--set", nargs="*", default=[], help="cambios clave=valor (p. ej. datos.dir_partituras=...)")
    a = ap.parse_args()
    cambios = {k: yaml.safe_load(v) for k, v in (kv.split("=", 1) for kv in a.set)}

    if a.modelo:  # red ya entrenada: solo hace falta valid (no depende de n_train)
        from asistente.reevaluar import cargar_red

        cfg, pred, commit_modelo, _ = cargar_red(a.modelo, cambios)
        n_train = cfg.datos.n_train
        splits = armar_grabaciones(C.desde_dict(C.aplicar_cambios(cfg.a_dict(), {"datos.n_train": 0})))
        origen = (
            f"red ya entrenada de `{Path(a.modelo).relative_to(Path(a.modelo).parents[2])}` "
            f"(commit del modelo `{commit_modelo}`; {n_train} tramos de entrenamiento, "
            f"{cfg.entrenamiento.epocas} épocas como máximo, semilla {cfg.semilla})"
        )
        return escribir(a, cfg, splits, pred, origen)
    cfg = C.cargar("configs/recomendado.yaml", {"datos.n_train": 24, "entrenamiento.epocas": a.epocas, **cambios})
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
    escribir(a, cfg, splits, pred, f"`configs/recomendado.yaml` (24 tramos de entrenamiento y {a.epocas} épocas)")


def escribir(a, cfg, splits, pred, origen: str):
    g = splits["valid"][a.grabacion]
    ds = Ventanas(splits["valid"], cfg, False, semilla=1000 + cfg.datos.semilla_datos)
    X, est, dv, m = ds.datos[a.grabacion]
    S = X[:, RAMAS["partitura"]]
    ev, tol, minp = cfg.evaluacion, cfg.evaluacion.tol_ms, cfg.evaluacion.min_pasos_aviso
    estado, dev_red = pred(X)  # red con ancla en la partitura: sus ms ya están en los inicios escritos

    dicho = reporte_hibrido(estado, X, g["bpm"], g["compas"], cfg.datos.paso_s, tol, minp, dev_red=dev_red)
    con_regla = reporte_hibrido(estado, X, g["bpm"], g["compas"], cfg.datos.paso_s, tol, minp, ms="regla")
    real = construir_reporte(est, dv * UNIDAD_DEV_MS, g["bpm"], g["compas"], cfg.datos.paso_s, tol, mask_inicio=m)

    def comparar(lista):
        par = [(x.tipo, x.tecla, x.paso) for x in lista]
        return emparejar_avisos(par, [(x.tipo, x.tecla, x.paso) for x in real], ev.tol_evento_pasos)["global"]

    g_, g_regla = comparar(dicho), comparar(con_regla)
    aciertos = round(g_["recall"] * len(real))

    cifra = g.get("compas_txt")
    txt_dicho = texto_reporte(dicho, resumen(dicho, S), g["bpm"], g["compas"], cifra)
    txt_real = texto_reporte(real, resumen(real, S), g["bpm"], g["compas"], cifra)
    perfil = {"nino": "niño"}.get(g.get("perfil"), g.get("perfil", "-"))
    md = f"""# Ejemplo de reporte para el estudiante

Generado por `python scripts/demo_reporte.py` (commit `{commit_actual()[0]}`). Tramo de valid de una
**partitura real de iniciación** ({g.get("obra", g["id"])}, {g.get("licencia", "-")}; obra no vista en
entrenamiento), tocada por un **estudiante simulado** (perfil {perfil}) a {g["bpm"]:.0f} pulsos por minuto en
{g.get("compas_txt", str(g["compas"]) + "/4")}. Modelo: {origen}, con avisos por nota escrita: la red
decide qué pasó con cada nota, y los ms son el **promedio** de lo que mide la red y lo que mide la regla en
el inicio escrito (E21). Una nota tocada muy lejos de su lugar se avisa como desviada, no como "no se tocó",
si el audio encuentra la tecla cerca (E22).

**Este ejercicio:** {len(dicho)} avisos del asistente y {len(real)} errores reales. Coinciden {aciertos}
(precisión {g_["precision"]:.2f}, recall {g_["recall"]:.2f}, F1 {g_["f1"]:.2f}; mismo tipo, misma tecla y ±80 ms).
Con los ms de la regla sola habrían sido {len(con_regla)} avisos, con F1 {g_regla["f1"]:.2f}
(precisión {g_regla["precision"]:.2f}, recall {g_regla["recall"]:.2f}). Es un solo tramo: las cifras confiables
son las de E21 y E22, promediadas en 16 tramos y 3 semillas (partituras, 112 tramos: 0.680 de F1 de avisos
con todo, contra 0.649 del híbrido de E11-E14).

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
