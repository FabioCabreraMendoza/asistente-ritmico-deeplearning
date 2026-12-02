"""Pérdida, entrenamiento (etapa 1: feature extraction) y evaluación por grabación completa."""

from __future__ import annotations

import copy
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

from .config import Config
from .constantes import CLASES, RAMAS, UNIDAD_DEV_MS
from .datos import Ventanas
from .linea_base import predecir_regla
from .metricas import (
    aplicar_emparejamiento,
    avisos,
    avisos_por_nota,
    combinar_ms,
    emparejar_avisos,
    f1_macro,
    f1_por_clase,
    filtrar_agregadas,
    golpes_emparejados,
    mae_ms,
    reanclar_en_partitura,
    regla_emparejada,
    reubicar_omitidas,
)
from .modelo import AsistenteRitmo


def elegir_dispositivo(nombre: str = "auto") -> str:
    if nombre != "auto":
        return nombre
    return "cuda" if torch.cuda.is_available() else "cpu"


def fijar_semilla(s: int):
    import random

    random.seed(s)
    np.random.seed(s)
    torch.manual_seed(s)


# ---------------------------------------------------------------------------------------- pérdida
def pesos_clase(conteo: np.ndarray, modo: str = "raiz", tope: float = 30.0) -> torch.Tensor:
    """Pesos contra el desbalance (casi todo es 'sin nota').
    ninguno: todos 1 | raiz: sqrt(max/n_c) (el del notebook) | inversa: max/n_c. Con tope."""
    razon = conteo.max() / np.maximum(conteo, 1)
    if modo == "ninguno":
        w = np.ones(4)
    elif modo == "raiz":
        w = razon**0.5
    elif modo == "inversa":
        w = razon
    else:
        raise ValueError(f"pesos_clase desconocido: {modo}")
    return torch.tensor(np.clip(w, 1, tope), dtype=torch.float32)


def objetivo_intervalos(dev, centros):
    """Etiqueta 'suave' por intervalos: el valor real se reparte entre los dos centros vecinos en
    proporción a la cercanía (120 ms con intervalos de 20 -> todo en 120; 130 -> mitad 120, mitad 140).
    Así el promedio ponderado de la etiqueta es exactamente el valor real."""
    paso = centros[1] - centros[0]
    x = ((dev.clamp(centros[0], centros[-1]) - centros[0]) / paso).unsqueeze(-1)
    idx = torch.arange(len(centros), device=dev.device, dtype=dev.dtype)
    return (1 - (x - idx).abs()).clamp(min=0)


def perdida(lg, dv, est, dev, m, w, gamma: float = 0.0, lam: float = 1.0, centros=None):
    """Entropía cruzada ponderada (focal si gamma > 0) + lam * pérdida de desviación enmascarada:
    smooth L1 (regresión) o entropía cruzada con etiqueta suave (intervalos, si se pasan `centros`)."""
    logp = F.log_softmax(lg.reshape(-1, 4), dim=-1)
    y = est.reshape(-1)
    logp_y = logp.gather(1, y[:, None])[:, 0]
    wy = w[y]
    foco = (1 - logp_y.exp()).pow(gamma) if gamma > 0 else 1.0
    l_est = -(wy * foco * logp_y).sum() / wy.sum()
    if centros is None:
        l_dev = (F.smooth_l1_loss(dv, dev, reduction="none") * m).sum() / m.sum().clamp(min=1.0)
    else:
        ce = -(objetivo_intervalos(dev, centros) * F.log_softmax(dv, dim=-1)).sum(-1)
        l_dev = (ce * m).sum() / m.sum().clamp(min=1.0)
    return l_est + lam * l_dev, l_est.detach(), l_dev.detach()


# ---------------------------------------------------------------------------------------- inferencia
def inicios_ventanas(T: int, W: int, H: int) -> list:
    ini = list(range(0, max(T - W, 0) + 1, H))
    if ini[-1] + W < T:
        ini.append(T - W)  # última ventana pegada al final para cubrir toda la grabación
    return ini


@torch.no_grad()
def predecir_grabacion(modelo, X: np.ndarray, W: int, H: int, device: str, apagar=(), bs: int = 64):
    """Predice una grabación completa con ventanas solapadas y promedia donde se solapan."""
    modelo.eval()
    T = len(X)
    X = X.copy()
    for rama in apagar:
        X[:, RAMAS[rama]] = 0
    ini = inicios_ventanas(T, W, H)
    prob = np.zeros((T, 88, 4), np.float32)
    dev = np.zeros((T, 88), np.float32)
    cuenta = np.zeros((T, 1), np.float32)
    for b in range(0, len(ini), bs):
        lote = ini[b : b + bs]
        xb = torch.from_numpy(np.stack([X[s : s + W] for s in lote])).to(device)
        lg, dv = modelo(xb)
        p, dv = lg.softmax(-1).cpu().numpy(), modelo.desviacion(dv).cpu().numpy()
        for j, s in enumerate(lote):
            prob[s : s + W] += p[j]
            dev[s : s + W] += dv[j]
            cuenta[s : s + W] += 1
    return prob / cuenta[:, :, None], dev / cuenta


def evaluar(predictor, datos: list, cfg: Config, apagar=(), por_nota: bool = False, filtrar_cercanas=True) -> dict:
    """predictor(X, apagar) -> (estado (T,88), dev (T,88) en 100 ms). datos: lista de (X, est, dev, m)."""
    Y, P, DP, DR, M, av_p, av_r = [], [], [], [], [], [], []
    tol, tolp, minp = cfg.evaluacion.tol_ms, cfg.evaluacion.tol_evento_pasos, cfg.evaluacion.min_pasos_aviso
    for r, (X, est, dev, m) in enumerate(datos):
        e_pred, d_pred = predictor(X, apagar)
        Y.append(est.ravel()), P.append(e_pred.ravel())
        DP.append(d_pred.ravel()), DR.append(dev.ravel()), M.append(m.ravel())
        # la tecla se marca con el número de grabación para no emparejar avisos de grabaciones distintas
        S = X[:, RAMAS["partitura"]] if cfg.modelo.ancla_dev == "partitura" else None
        if por_nota and S is not None:
            lista = avisos_por_nota(
                e_pred, d_pred * UNIDAD_DEV_MS, S, tol, min_pasos=minp, filtrar_cercanas=filtrar_cercanas
            )
        else:
            lista = avisos(e_pred, d_pred * UNIDAD_DEV_MS, tol, min_pasos=minp, partitura=S)
        av_p += [(t, r * 1000 + k, i) for t, k, i in lista]
        av_r += [(t, r * 1000 + k, i) for t, k, i in avisos(est, dev * UNIDAD_DEV_MS, tol, mask_inicio=m)]
    f1 = f1_por_clase(np.concatenate(Y), np.concatenate(P))
    DP_, DR_, M_ = np.concatenate(DP), np.concatenate(DR), np.concatenate(M)
    av = emparejar_avisos(av_p, av_r, tolp)
    res = {f"f1_{c.replace(' ', '_')}": f1[c]["f1"] for c in CLASES}
    res.update(
        f1_macro=f1_macro(f1),
        mae_ms=mae_ms(DP_, DR_, M_),
        mae0_ms=mae_ms(np.zeros_like(DR_), DR_, M_),  # referencia: predecir siempre 0 ms
        mae_desv_ms=mae_ms(DP_, DR_, M_, solo_desde_ms=tol),  # solo notas realmente desviadas
        mae0_desv_ms=mae_ms(np.zeros_like(DR_), DR_, M_, solo_desde_ms=tol),
        f1_avisos=av["global"]["f1"],
        prec_avisos=av["global"]["precision"],
        rec_avisos=av["global"]["recall"],
        **{f"f1_aviso_{t}": av[t]["f1"] for t in ("omitida", "agregada", "tarde", "temprano")},
    )
    return res


def predictor_red(modelo, cfg: Config, device: str):
    W, H = cfg.datos.ventana, cfg.datos.salto

    def f(X, apagar=()):
        prob, dev = predecir_grabacion(modelo, X, W, H, device, apagar)
        return prob.argmax(-1), dev

    return f


def predictor_regla(cfg: Config):
    def f(X, apagar=()):
        X = X.copy()
        for rama in apagar:
            X[:, RAMAS[rama]] = 0
        return predecir_regla(X, cfg.datos.paso_s, ancla=cfg.modelo.ancla_dev)

    return f


def predictor_hibrido(predictor, cfg: Config):
    """Estado de la red + desviación medida por la regla (pico de audio más cercano al inicio escrito).
    Solo tiene sentido con ancla_dev=partitura (E11)."""
    regla = predictor_regla(cfg)

    def f(X, apagar=()):
        estado, _ = predictor(X, apagar)
        _, dev = regla(X, apagar)
        return estado, dev

    return f


def predictor_red_en_partitura(predictor, cfg: Config):
    """La red sola, leída en los inicios escritos (para compararla con el híbrido en igualdad de condiciones).

    Con ancla_dev=partitura la red ya pone los ms en el inicio escrito y no se toca nada. Con ancla tocada
    se reubican con `reanclar_en_partitura`, usando solo salidas de la red (no la regla).
    """

    def f(X, apagar=()):
        estado, dev = predictor(X, apagar)
        if cfg.modelo.ancla_dev != "partitura":
            dev = reanclar_en_partitura(estado, dev, X[:, RAMAS["partitura"]])
        return estado, dev

    return f


def predictor_combinado(
    predictor,
    cfg: Config,
    modo: str,
    umbral_ms: float = 0.0,
    reubicar: str = "no",
    emparejar: str = "no",
    agregadas: str = "radio",
):
    """Estado de la red + ms combinados de la red y la regla según `modo` (ver `combinar_ms`). `reubicar`:
    notas muy desviadas en vez de "no se tocó" (`metricas.reubicar_omitidas`, E22). `emparejar`: cada golpe
    de audio explica una sola nota escrita de su tecla (`metricas.regla_emparejada`, E23). `agregadas`: avisos
    "de más" respaldados por el audio (`metricas.filtrar_agregadas`, E24; con "golpe_libre" o "emparejado",
    evaluar con `filtrar_cercanas=False`, porque el filtro por distancia ya se aplicó o se reemplazó)."""
    from dataclasses import replace

    cfg_p = replace(cfg, modelo=replace(cfg.modelo, ancla_dev="partitura"))  # la regla mide en el inicio escrito
    red, regla = predictor_red_en_partitura(predictor, cfg), predictor_regla(cfg_p)

    def f(X, apagar=()):
        estado, dev_red = red(X, apagar)
        _, dev_regla = regla(X, apagar)
        S = X[:, RAMAS["partitura"]]
        if emparejar != "no":
            A = X[:, RAMAS["audio"]] if "audio" not in apagar else np.zeros_like(X[:, RAMAS["audio"]])
            dev_regla, conf, perd = regla_emparejada(A, S, cfg.datos.paso_s)
        dev = combinar_ms(dev_red, dev_regla, modo, cfg.evaluacion.tol_ms, umbral_ms)
        if emparejar != "no":
            dev = aplicar_emparejamiento(dev, dev_regla, conf, perd, emparejar)
        estado, dev = reubicar_omitidas(estado, dev, dev_regla, S, reubicar)
        if agregadas != "radio":
            A = X[:, RAMAS["audio"]] if "audio" not in apagar else np.zeros_like(X[:, RAMAS["audio"]])
            estado = filtrar_agregadas(estado, golpes_emparejados(A, S, cfg.datos.paso_s), agregadas, partitura=S)
        return estado, dev

    return f


def evaluar_completo(predictor, datos, cfg: Config, prefijo: str) -> dict:
    res = {f"{prefijo}_{k}": v for k, v in evaluar(predictor, datos, cfg).items()}
    if cfg.evaluacion.sensibilidad:
        for rama in cfg.modelo.entradas:
            r = evaluar(predictor, datos, cfg, apagar=(rama,))
            res[f"{prefijo}_f1_macro_sin_{rama}"] = r["f1_macro"]
    return res


# ---------------------------------------------------------------------------------------- entrenamiento
def _apagar_ramas_al_azar(X: torch.Tensor, p: float, gen: torch.Generator):
    """Aumento: en cada ventana, con probabilidad p se apaga el video o el audio (robustez)."""
    if p <= 0:
        return X
    B = X.shape[0]
    apagar = torch.rand(B, generator=gen) < p
    cual = torch.rand(B, generator=gen) < 0.5
    X = X.clone()
    X[apagar & cual, :, RAMAS["video"]] = 0
    X[apagar & ~cual, :, RAMAS["audio"]] = 0
    return X


def ruta_inicial(cfg: Config, resultados: str | None = None) -> str:
    """Carpeta de la red de partida para afinar (`entrenamiento.inicializar`), o "" si se entrena desde cero."""
    import os

    r = cfg.entrenamiento.inicializar.format(semilla=cfg.semilla)
    if r and not os.path.isabs(r) and resultados:
        r = os.path.join(resultados, r)
    return r


def entrenar(cfg: Config, splits: dict, registrar=print, resultados: str | None = None):
    """Etapa 1. Devuelve (predictor, historia, info). Selecciona la mejor época por F1 macro en valid.
    Con `entrenamiento.inicializar`, parte de los pesos de una red ya entrenada (afinar, E27)."""
    fijar_semilla(cfg.semilla)
    device = elegir_dispositivo(cfg.entrenamiento.dispositivo)
    sd = cfg.datos.semilla_datos
    ds_va = Ventanas(splits["valid"], cfg, False, semilla=1000 + sd)
    if cfg.modelo.tipo == "regla":
        return predictor_regla(cfg), [], dict(parametros=0, mejor_epoca=0, epocas=0, dispositivo="cpu", ds_va=ds_va)

    tr = cfg.entrenamiento
    ds_tr = Ventanas(splits["train"], cfg, True, semilla=cfg.semilla)
    w = pesos_clase(ds_tr.conteo_clases(), tr.pesos_clase, tr.tope_peso).to(device)
    modelo = AsistenteRitmo(cfg.modelo).to(device)
    inicial = ruta_inicial(cfg, resultados)
    if inicial:
        import glob

        pesos = sorted(glob.glob(f"{inicial}/modelo_*.pt"))
        if not pesos:
            raise FileNotFoundError(f"No hay pesos (modelo_*.pt) para afinar en {inicial}")
        modelo.load_state_dict(torch.load(pesos[-1], map_location=device))
        registrar(f"afinando desde {pesos[-1]}")
    opt = torch.optim.AdamW(modelo.parameters(), lr=tr.lr, weight_decay=tr.weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, tr.epocas) if tr.programador == "coseno" else None
    gen = torch.Generator().manual_seed(cfg.semilla)
    pred = predictor_red(modelo, cfg, device)

    historia, mejor, mejor_estado, sin_mejora = [], -1.0, None, 0
    for ep in range(tr.epocas):
        t0 = time.time()
        ds_tr.nueva_epoca(ep + 1)
        modelo.train()
        tot = te = td = n = 0.0
        for X, est, dev, m in DataLoader(ds_tr, batch_size=tr.batch, shuffle=True, generator=gen):
            X = _apagar_ramas_al_azar(X, cfg.aumentos.apagar_rama_p, gen)
            X, est, dev, m = (t.to(device) for t in (X, est, dev, m))
            lg, dv = modelo(X)
            loss, le, ld = perdida(lg, dv, est, dev, m, w, tr.gamma_focal, tr.lam_dev, getattr(modelo, "centros", None))
            opt.zero_grad()
            loss.backward()
            if tr.recorte_grad:
                nn.utils.clip_grad_norm_(modelo.parameters(), tr.recorte_grad)
            opt.step()
            k = len(X)
            tot, te, td, n = tot + loss.item() * k, te + le.item() * k, td + ld.item() * k, n + k
        if sched:
            sched.step()
        va = evaluar(pred, ds_va.datos, cfg)
        fila = dict(
            epoca=ep + 1,
            perdida=tot / n,
            perdida_estado=te / n,
            perdida_dev=td / n,
            valid_f1_macro=va["f1_macro"],
            valid_mae_ms=va["mae_ms"],
            valid_f1_avisos=va["f1_avisos"],
            segundos=time.time() - t0,
        )
        historia.append(fila)
        registrar(
            f"época {ep + 1:2d} | pérdida {fila['perdida']:.3f} | F1 macro (valid) {va['f1_macro']:.3f}"
            f" | F1 avisos {va['f1_avisos']:.3f} | MAE {va['mae_ms']:.0f} ms | {fila['segundos']:.1f} s"
        )
        if va["f1_macro"] > mejor:
            mejor, mejor_estado, sin_mejora = va["f1_macro"], copy.deepcopy(modelo.state_dict()), 0
            mejor_epoca = ep + 1
        else:
            sin_mejora += 1
            if tr.paciencia and sin_mejora >= tr.paciencia:
                registrar(f"parada temprana: {tr.paciencia} épocas sin mejorar")
                break
    modelo.load_state_dict(mejor_estado)
    from .modelo import n_parametros

    info = dict(
        parametros=n_parametros(modelo),
        mejor_epoca=mejor_epoca,
        epocas=len(historia),
        dispositivo=device,
        modelo=modelo,
        ds_va=ds_va,
    )
    return pred, historia, info
