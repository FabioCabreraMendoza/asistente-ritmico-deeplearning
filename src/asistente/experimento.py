"""Correr una configuración o un barrido de variantes, y dejarlo anotado.

Uso:
  python -m asistente.experimento configs/base.yaml                       # una corrida
  python -m asistente.experimento configs/base.yaml --set modelo.oculto=256 entrenamiento.lr=3e-4
  python -m asistente.experimento --barrido configs/E01_ablacion_ramas.yaml  # todas sus variantes y semillas

Formato de un barrido (YAML):
  experimento: E01_ablacion_ramas
  pregunta: "..."            # qué se quiere saber
  hipotesis: "..."           # qué se espera y por qué (se escribe ANTES de correr)
  base: base.yaml            # relativo al archivo del barrido
  comunes: {entrenamiento.epocas: 15}
  semillas: [1, 2, 3]
  variantes:                 # nombre -> cambios con claves con puntos
    completo: {}
    solo_partitura: {modelo.entradas: [partitura]}
  rejilla:                   # opcional: producto cartesiano, se suma a 'variantes'
    entrenamiento.lr: [1.0e-4, 1.0e-3]
"""

from __future__ import annotations

import argparse
import datetime as dt
import itertools
import json
import time
from pathlib import Path

import yaml

from . import config as C
from .registro import anotar, commit_actual

REGISTRO = "registro/experimentos.csv"
RESULTADOS = "resultados"


def correr(
    cfg: C.Config,
    experimento: str = "manual",
    variante: str = "base",
    cambios: dict | None = None,
    registro: str = REGISTRO,
    resultados: str = RESULTADOS,
    splits: dict | None = None,
    guardar_modelo: bool = False,
) -> dict:
    from .datos import armar_grabaciones
    from .entrenamiento import entrenar, evaluar_completo

    t0 = time.time()
    splits = splits or armar_grabaciones(cfg)
    pred, historia, info = entrenar(cfg, splits, resultados=resultados)
    fila = dict(
        fecha=dt.datetime.now().isoformat(timespec="seconds"),
        experimento=experimento,
        variante=variante,
        semilla=cfg.semilla,
        commit=commit_actual()[0],
        codigo_sin_commit=commit_actual()[1],
        huella=cfg.huella(),
        tipo=cfg.modelo.tipo,
        parametros=info["parametros"],
        epocas=info["epocas"],
        mejor_epoca=info["mejor_epoca"],
        dispositivo=info["dispositivo"],
        **_entorno(info["dispositivo"]),
    )
    if cfg.entrenamiento.inicializar:
        fila["inicializado_desde"] = cfg.entrenamiento.inicializar.format(semilla=cfg.semilla)
    fila.update(evaluar_completo(pred, info["ds_va"].datos, cfg, "valid"))
    if cfg.modelo.tipo != "regla":
        fila.update(evaluar_hibrido(pred, cfg, splits["valid"], info["ds_va"]))
    elif cfg.modelo.ancla_dev == "partitura":  # la regla con avisos por nota escrita (E14)
        from .entrenamiento import evaluar

        r = evaluar(pred, info["ds_va"].datos, cfg, por_nota=True)
        fila.update({f"valid_nota_{k}": r[k] for k in ("f1_avisos", "prec_avisos", "rec_avisos")})
    if cfg.evaluacion.usar_test:
        from .datos import Ventanas

        ds_te = Ventanas(splits["test"], cfg, False, semilla=2000 + cfg.datos.semilla_datos)
        fila.update(evaluar_completo(pred, ds_te.datos, cfg, "test"))
    fila["segundos"] = round(time.time() - t0, 1)
    fila["cambios"] = cambios or {}

    carpeta = Path(resultados) / experimento / variante / f"s{cfg.semilla}"
    carpeta.mkdir(parents=True, exist_ok=True)
    (carpeta / "config.yaml").write_text(yaml.safe_dump(cfg.a_dict(), allow_unicode=True, sort_keys=False))
    (carpeta / "historia.json").write_text(json.dumps(historia, indent=1))
    (carpeta / "metricas.json").write_text(json.dumps(fila, indent=1, ensure_ascii=False, default=str))
    if guardar_modelo and "modelo" in info:
        import torch

        torch.save(info["modelo"].state_dict(), carpeta / f"modelo_{fila['commit']}.pt")
    if registro:
        anotar(registro, fila)
    return fila


def evaluar_hibrido(pred, cfg: C.Config, grabaciones_valid: list, ds_va) -> dict:
    """Híbrido (E11-E13): estado de la red + ms medidos por la regla en el inicio escrito. También la red
    sola medida igual (columnas valid_red_nota_*, E19-E20): mismas etiquetas, avisos por nota, y los ms de
    la propia red leídos en el inicio escrito.

    Se evalúa siempre contra etiquetas ancladas en la partitura, cualquiera sea el ancla con la que se
    entrenó la red: así el híbrido con una red de ancla tocada y el de una red de ancla en la partitura
    se miden igual. Si la red se entrenó con ancla tocada, se arma un valid con las etiquetas ancladas
    en la partitura: mismas entradas y mismos errores sorteados (la misma semilla); solo cambia dónde se
    anota la desviación.
    """
    from .datos import Ventanas
    from .entrenamiento import evaluar, predictor_hibrido, predictor_red_en_partitura

    cfg_p = C.desde_dict(C.aplicar_cambios(cfg.a_dict(), {"modelo.ancla_dev": "partitura"}))
    datos = ds_va.datos
    if cfg.modelo.ancla_dev != "partitura":
        datos = Ventanas(grabaciones_valid, cfg_p, False, semilla=ds_va.semilla).datos
    claves = (
        "f1_avisos",
        "prec_avisos",
        "rec_avisos",
        "mae_desv_ms",
        "mae_ms",
        "f1_aviso_tarde",
        "f1_aviso_temprano",
        "f1_aviso_omitida",
        "f1_aviso_agregada",
    )
    out = {}
    for prefijo, por_nota in (("valid_hibrido_", False), ("valid_hibrido_nota_", True)):
        hib = evaluar(predictor_hibrido(pred, cfg_p), datos, cfg_p, por_nota=por_nota)
        out.update({f"{prefijo}{k}": hib[k] for k in claves})
    red = evaluar(predictor_red_en_partitura(pred, cfg), datos, cfg_p, por_nota=True)
    out.update({f"valid_red_nota_{k}": red[k] for k in claves})
    return out


def variantes_de_barrido(barrido: dict) -> dict:
    variantes = dict(barrido.get("variantes") or {})
    rejilla = barrido.get("rejilla") or {}
    if rejilla:
        claves = list(rejilla)
        for valores in itertools.product(*(rejilla[k] for k in claves)):
            nombre = ",".join(f"{k.split('.')[-1]}={v}" for k, v in zip(claves, valores))
            variantes[nombre] = dict(zip(claves, valores))
    return variantes or {"base": {}}


def _entorno(dispositivo: str) -> dict:
    """Versión de torch y nombre de la GPU (reproducibilidad, CLAUDE.md 12.3)."""
    import torch

    gpu = torch.cuda.get_device_name(0) if dispositivo.startswith("cuda") and torch.cuda.is_available() else ""
    return dict(torch=torch.__version__, gpu=gpu)


def _hechas(registro: str, experimento: str) -> set:
    from .registro import leer

    if not registro or not Path(registro).exists():
        return set()
    return {(f["variante"], str(f["semilla"]), f["huella"]) for f in leer(registro) if f["experimento"] == experimento}


def correr_barrido(
    ruta: str,
    registro: str = REGISTRO,
    resultados: str = RESULTADOS,
    solo: list | None = None,
    semillas: list | None = None,
    cambios_extra: dict | None = None,
    saltar_hechas: bool = False,
    guardar_modelo: bool = False,
) -> list:
    """`cambios_extra` se aplica a todas las variantes (p. ej. las carpetas de datos en Colab).
    `saltar_hechas`: no repite una corrida que ya está en el registro con la misma configuración
    (para retomar un barrido largo si Colab se desconecta). `guardar_modelo`: guarda los pesos de la mejor
    época de cada red en su carpeta de resultados (unos 4 MB con 256 unidades)."""
    from .datos import armar_grabaciones

    ruta = Path(ruta)
    b = C.leer_yaml(ruta)
    base = C.leer_yaml(ruta.parent / b.get("base", "base.yaml"))
    base = C.aplicar_cambios(base, b.get("comunes") or {})
    variantes = variantes_de_barrido(b)
    hechas = _hechas(registro, b["experimento"]) if saltar_hechas else set()
    if solo:
        variantes = {k: v for k, v in variantes.items() if k in solo}
    semillas = semillas or b.get("semillas") or [base.get("semilla", 7)]
    print(f"== {b['experimento']}: {len(variantes)} variantes x {len(semillas)} semillas")
    print(f"   pregunta: {b.get('pregunta', '-')}")
    filas, cache = [], {}
    for nombre, cambios in variantes.items():
        for s in semillas:
            cfg = C.desde_dict(C.aplicar_cambios(base, {**cambios, **(cambios_extra or {}), "semilla": s}))
            if (nombre, str(s), cfg.huella()) in hechas:
                print(f"-- {nombre} | semilla {s}: ya está en el registro, se salta")
                continue
            clave = json.dumps(cfg.a_dict()["datos"], sort_keys=True)
            if clave not in cache:  # mismas grabaciones para todas las variantes con los mismos datos
                cache[clave] = armar_grabaciones(cfg)
            print(f"-- {nombre} | semilla {s}")
            f = correr(cfg, b["experimento"], nombre, cambios, registro, resultados, cache[clave], guardar_modelo)
            print(
                f"   valid: F1 macro {f['valid_f1_macro']:.3f} | F1 avisos {f['valid_f1_avisos']:.3f}"
                f" | MAE {f['valid_mae_ms']:.1f} ms (predecir 0: {f['valid_mae0_ms']:.1f}) | {f['segundos']} s"
            )
            filas.append(f)
    return filas


def _valor(texto: str):
    return yaml.safe_load(texto)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("config", nargs="?", help="YAML de una corrida")
    ap.add_argument("--barrido", help="YAML de un barrido de variantes")
    ap.add_argument("--set", nargs="*", default=[], help="cambios clave=valor, p. ej. modelo.oculto=256")
    ap.add_argument("--solo", nargs="*", help="correr solo estas variantes del barrido")
    ap.add_argument("--semillas", nargs="*", type=int, help="reemplaza las semillas del barrido")
    ap.add_argument("--registro", default=REGISTRO)
    ap.add_argument("--resultados", default=RESULTADOS)
    ap.add_argument("--experimento", default="manual")
    ap.add_argument("--guardar-modelo", action="store_true", help="guardar los pesos de cada red entrenada")
    ap.add_argument("--saltar-hechas", action="store_true", help="barrido: no repetir corridas ya registradas")
    a = ap.parse_args(argv)
    if a.barrido:
        cambios = {k: _valor(v) for k, v in (kv.split("=", 1) for kv in a.set)}
        correr_barrido(
            a.barrido, a.registro, a.resultados, a.solo, a.semillas, cambios, a.saltar_hechas, a.guardar_modelo
        )
        return
    if not a.config:
        ap.error("falta el YAML de la corrida o --barrido")
    cambios = dict(kv.split("=", 1) for kv in a.set)
    cambios = {k: _valor(v) for k, v in cambios.items()}
    cfg = C.cargar(a.config, cambios)
    f = correr(cfg, a.experimento, cfg.nombre, cambios, a.registro, a.resultados, guardar_modelo=a.guardar_modelo)
    print(json.dumps({k: v for k, v in f.items() if k.startswith(("valid", "test"))}, indent=1))


if __name__ == "__main__":
    main()
