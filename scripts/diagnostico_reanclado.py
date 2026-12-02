"""¿Sabe una red con ancla TOCADA dónde poner sus ms? (diagnóstico de E20, 1/12/2026)

Carga una red guardada con `--guardar-modelo` y, en las notas de valid desviadas >= 50 ms, compara su error en
ms según dónde se lea su cabeza de desviación:
- oráculo: en el inicio tocado real (así lo miden E13, E16 y E18; en uso real nadie sabe ese paso);
- inicio de tramo: en el inicio de "correcta" que predijo la red más cercano al inicio escrito (lo que usa
  `metricas.reanclar_en_partitura`);
- consistente: el paso cuya desviación predicha mejor explica la distancia al inicio escrito;
- cero: predecir siempre 0 ms (referencia).
También cuenta a cuántos pasos del inicio tocado real cae el inicio de tramo predicho.

Uso: python scripts/diagnostico_reanclado.py resultados/E20_red_sola_pianovam/pv_maestro_96/s1
"""

import argparse
import glob

import numpy as np
import torch

from asistente import config as C
from asistente.constantes import CORRECTA, UNIDAD_DEV_MS
from asistente.datos import Ventanas, armar_grabaciones
from asistente.entrenamiento import predecir_grabacion
from asistente.modelo import AsistenteRitmo


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("carpeta", help="carpeta de una corrida con config.yaml y modelo_*.pt")
    ap.add_argument("--set", nargs="*", default=[], help="cambios clave=valor (p. ej. carpetas de datos)")
    a = ap.parse_args(argv)
    cambios = dict(kv.split("=", 1) for kv in a.set)
    cfg = C.cargar(f"{a.carpeta}/config.yaml", {**cambios, "datos.n_train": 0})
    cfg_p = C.desde_dict(C.aplicar_cambios(cfg.a_dict(), {"modelo.ancla_dev": "partitura"}))
    m = AsistenteRitmo(cfg.modelo)
    m.load_state_dict(torch.load(sorted(glob.glob(f"{a.carpeta}/modelo_*.pt"))[-1], map_location="cpu"))
    m.eval()
    g = armar_grabaciones(cfg)["valid"]
    sem = 1000 + cfg.datos.semilla_datos  # la misma semilla de valid que el entrenamiento: mismos errores
    datos_p = Ventanas(g, cfg_p, False, semilla=sem).datos
    paso = cfg.datos.paso_s * 1000
    err = {k: [] for k in ("oraculo", "inicio_de_tramo", "consistente", "cero")}
    dist = []
    for X, _, devp, mp in datos_p:
        prob, dv = predecir_grabacion(m, X, cfg.datos.ventana, cfg.datos.salto, "cpu")
        e, dv = prob.argmax(-1), dv * UNIDAD_DEV_MS
        previo = np.vstack([np.full((1, e.shape[1]), -1), e[:-1]])
        inicios = (e == CORRECTA) & (previo != CORRECTA)
        for i, k in zip(*np.nonzero(mp > 0)):
            real = devp[i, k] * UNIDAD_DEV_MS
            if abs(real) < cfg.evaluacion.tol_ms:
                continue
            j_real = i + int(round(real / paso))
            err["cero"].append(abs(real))
            err["oraculo"].append(abs(dv[j_real, k] - real) if 0 <= j_real < len(e) else abs(real))
            lo, hi = max(0, i - 8), min(len(e), i + 9)
            c = lo + np.nonzero(inicios[lo:hi, k])[0]
            if len(c):
                j = c[np.argmin(abs(c - i))]
                err["inicio_de_tramo"].append(abs(dv[j, k] - real))
                dist.append(j - j_real)
            else:
                err["inicio_de_tramo"].append(abs(real))
                dist.append(None)
            cand = lo + np.nonzero(e[lo:hi, k] == CORRECTA)[0]
            if len(cand):
                j = cand[np.argmin(abs((cand - i) * paso - dv[cand, k]))]
                err["consistente"].append(abs(dv[j, k] - real))
            else:
                err["consistente"].append(abs(real))
    for k, v in err.items():
        print(f"{k:16s} MAE en notas desviadas: {np.mean(v):6.1f} ms (n={len(v)})")
    d = [x for x in dist if x is not None]
    print(
        "inicio de tramo predicho - inicio tocado real:",
        f"exacto {sum(x == 0 for x in d)}, a 1-3 pasos {sum(0 < abs(x) <= 3 for x in d)},",
        f"a más de 3 {sum(abs(x) > 3 for x in d)}, sin inicio a <= 8 pasos {dist.count(None)}",
    )


if __name__ == "__main__":
    main()
