"""Volver a evaluar redes ya entrenadas (pesos guardados con --guardar-modelo), sin reentrenar.

E21: con la misma red, ¿qué forma de decidir los ms y los avisos le da al estudiante menos avisos falsos?
Se reconstruye el mismo valid del entrenamiento (misma semilla), se lee la red en los inicios escritos y se
prueban las estrategias de `entrenamiento.combinar_ms`. Cada modelo deja una fila en el registro.

Uso:
  python -m asistente.reevaluar configs/E21_avisos_red.yaml --resultados resultados --registro registro/experimentos.csv

Formato del YAML:
  experimento: E21_avisos_red
  pregunta / hipotesis: ...
  split: valid               # o test (E25: solo al cierre de un hito; nunca para elegir)
  modelos: [E19_red_sola_partituras/partituras_112, ...]   # carpetas dentro de --resultados (todas sus semillas)
           # o {carpeta: ..., cambios: {datos.n_test: 9}} para cambiar algo solo al evaluar ese modelo
  estrategias: {regla: {modo: regla}, umbral_75: {modo: umbral, umbral_ms: 75}, ...}
               # estado: regla -> la regla sola, sin red (línea base sin aprendizaje); con reubicar, emparejar o
               #   agregadas, la regla con ese posprocesado (sin red)
               # opcional en cada una: reubicar: estricta | amplia (notas muy desviadas, E22)
               # y emparejar: perdedoras | conflictos (notas repetidas de la misma tecla, E23)
               # y agregadas: exigir_golpe | golpe_libre | emparejado (avisos "de más" con respaldo del audio, E24)
"""

from __future__ import annotations

import argparse
import datetime as dt
import glob
from pathlib import Path

import yaml

from . import config as C
from .experimento import _entorno
from .registro import anotar, commit_actual

CLAVES = (
    "f1_avisos",
    "prec_avisos",
    "rec_avisos",
    "mae_desv_ms",
    "f1_aviso_tarde",
    "f1_aviso_temprano",
    "f1_aviso_omitida",  # desde E22 (antes no se anotaban)
    "f1_aviso_agregada",
)


def cargar_red(carpeta: str, cambios: dict | None = None):
    """-> (cfg, predictor) de una corrida guardada (config.yaml + modelo_<commit>.pt)."""
    import torch

    from .entrenamiento import elegir_dispositivo, predictor_red
    from .modelo import AsistenteRitmo

    cfg = C.cargar(Path(carpeta) / "config.yaml", cambios or {})
    pesos = sorted(glob.glob(str(Path(carpeta) / "modelo_*.pt")))
    if not pesos:
        raise FileNotFoundError(f"No hay pesos (modelo_*.pt) en {carpeta}: ¿se corrió con --guardar-modelo?")
    device = elegir_dispositivo(cfg.entrenamiento.dispositivo)
    modelo = AsistenteRitmo(cfg.modelo)
    modelo.load_state_dict(torch.load(pesos[-1], map_location=device))
    modelo.to(device).eval()
    return cfg, predictor_red(modelo, cfg, device), Path(pesos[-1]).stem.removeprefix("modelo_"), device


SEMILLA_SPLIT = {"valid": 1000, "test": 2000}  # las mismas que usa el entrenamiento (entrenar y correr)


def datos_en_partitura(cfg: C.Config, split: str = "valid"):
    """El valid (o el test) del entrenamiento: mismas grabaciones y mismos errores sorteados, con etiquetas en el
    inicio escrito. No depende de n_train, así que no se arma el train (`datos.n_train: 0`)."""
    from .datos import Ventanas, armar_grabaciones

    otro = "valid" if split == "test" else "test"
    cambios = {"datos.n_train": 0, f"datos.n_{otro}": 0, "modelo.ancla_dev": "partitura"}
    sin_train = C.desde_dict(C.aplicar_cambios(cfg.a_dict(), cambios))
    g = armar_grabaciones(sin_train)[split]
    return sin_train, Ventanas(g, sin_train, False, semilla=SEMILLA_SPLIT[split] + cfg.datos.semilla_datos).datos


def valid_en_partitura(cfg: C.Config):
    return datos_en_partitura(cfg, "valid")


def reevaluar_carpeta(carpeta: str, estrategias: dict, cambios: dict | None = None, split: str = "valid") -> dict:
    from .entrenamiento import evaluar, predictor_combinado, predictor_regla

    cfg, pred, commit_modelo, device = cargar_red(carpeta, cambios)
    cfg_p, datos = datos_en_partitura(cfg, split)
    fila = {"f1_macro": evaluar(pred, datos, cfg_p)["f1_macro"], "n_grabaciones": len(datos)}
    for nombre, e in estrategias.items():
        agr = e.get("agregadas", "radio")
        if e.get("estado") == "regla":  # la regla sola (sin red), con avisos por nota
            pc = predictor_regla(cfg_p)
            fila[f"{nombre}_f1_macro"] = evaluar(pc, datos, cfg_p)["f1_macro"]
            if any(k in e for k in ("reubicar", "emparejar", "agregadas")):  # + el posprocesado de E22-E24
                reub, emp = e.get("reubicar", "no"), e.get("emparejar", "no")
                pc = predictor_combinado(pc, cfg_p, "regla", 0.0, reub, emp, agr)
        else:
            pc = predictor_combinado(
                pred, cfg, e["modo"], e.get("umbral_ms", 0.0), e.get("reubicar", "no"), e.get("emparejar", "no"), agr
            )
        r = evaluar(pc, datos, cfg_p, por_nota=True, filtrar_cercanas=agr in ("radio", "exigir_golpe"))
        fila.update({f"{nombre}_{k}": r[k] for k in CLAVES})
    return dict(cfg=cfg, commit_modelo=commit_modelo, metricas=fila, dispositivo=device)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("yaml", help="YAML con experimento, modelos y estrategias")
    ap.add_argument("--resultados", default="resultados", help="carpeta donde están los modelos guardados")
    ap.add_argument("--registro", default="registro/experimentos.csv")
    ap.add_argument("--set", nargs="*", default=[], help="cambios clave=valor (p. ej. carpetas de datos)")
    a = ap.parse_args(argv)
    b = C.leer_yaml(a.yaml)
    cambios = {k: yaml.safe_load(v) for k, v in (kv.split("=", 1) for kv in a.set)}
    split = b.get("split", "valid")
    if split not in SEMILLA_SPLIT:
        raise SystemExit(f"split desconocido: {split}")
    print(f"== {b['experimento']} ({split}): {b.get('pregunta', '-')}")
    for entrada in b["modelos"]:
        m = entrada if isinstance(entrada, str) else entrada["carpeta"]
        cambios_m = {**cambios, **({} if isinstance(entrada, str) else entrada.get("cambios") or {})}
        carpetas = sorted(glob.glob(str(Path(a.resultados) / m / "s*")))
        if not carpetas:
            print(f"-- {m}: no hay corridas guardadas en {a.resultados}, se salta")
        for c in carpetas:
            r = reevaluar_carpeta(c, b["estrategias"], cambios_m, split)
            cfg, met = r["cfg"], r["metricas"]
            fila = dict(
                fecha=dt.datetime.now().isoformat(timespec="seconds"),
                experimento=b["experimento"],
                variante=m.split("/")[-1],
                semilla=cfg.semilla,
                commit=commit_actual()[0],
                codigo_sin_commit=commit_actual()[1],
                huella=cfg.huella(),
                tipo=cfg.modelo.tipo,
                origen=m,
                commit_modelo=r["commit_modelo"],
                dispositivo=r["dispositivo"],
                **_entorno(r["dispositivo"]),  # la GPU cambia decimales mínimos de la salida de la red (E21)
                **{f"{split}_{k}": v for k, v in met.items()},
            )
            if a.registro:
                anotar(a.registro, fila)
            avisos = " | ".join(f"{n} {met[f'{n}_f1_avisos']:.3f}" for n in b["estrategias"])
            n = met["n_grabaciones"]
            print(
                f"-- {m} | semilla {cfg.semilla} | {n} grabaciones | F1 macro {met['f1_macro']:.3f} | avisos: {avisos}"
            )


if __name__ == "__main__":
    main()
