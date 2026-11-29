"""Pruebas sin torch ni datos: piano-roll, simulación, etiquetas, métricas, reporte, configuración."""

import numpy as np
import pytest

from asistente import config as C
from asistente.constantes import AGREGADA, CORRECTA, LA0, OMITIDA, RAMAS
from asistente.datos import Ventanas, armar_grabaciones
from asistente.linea_base import predecir_regla
from asistente.metricas import avisos, emparejar_avisos, f1_binario, f1_macro, f1_onsets, f1_por_clase, mae_ms
from asistente.partitura import etiquetas_completas, notas_a_roll, simular_partitura
from asistente.registro import anotar, leer
from asistente.reporte import compas_y_tiempo, nombre_nota, reportar_errores
from asistente.sintetico import desplazar, grabacion_sintetica


def cfg_chica(**cambios):
    base = {"datos": {"n_train": 2, "n_valid": 1, "n_test": 1, "dur_s": 10}}
    return C.desde_dict(C.aplicar_cambios(base, cambios))


# ------------------------------------------------------------------ piano-roll y simulación
def test_notas_a_roll_frame_y_onset():
    frame, onset = notas_a_roll([(60, 0.0, 0.2), (62, 0.4, 0.41)], 20)
    k = 60 - LA0
    assert frame[0:5, k].sum() == 5 and frame[5, k] == 0
    assert onset[0, k] == 1 and onset[1:, k].sum() == 0
    assert frame[10, 62 - LA0] == 1  # nota más corta que un paso: al menos 1 paso


def test_simulacion_coherente_con_lo_tocado():
    rng = np.random.default_rng(0)
    tocadas = np.array([(60 + (i % 5), i * 0.5, i * 0.5 + 0.4) for i in range(200)], float)
    partitura, ev = simular_partitura(tocadas, rng, p_omit=0.1, p_agr=0.1, p_desv=0.2)
    tipos = ev[:, 0].astype(int)
    assert (tipos == AGREGADA).sum() > 5 and (tipos == OMITIDA).sum() > 5
    # agregada: se tocó y no está en la partitura; omitida: está en la partitura y no se tocó
    assert len(partitura) == (tipos == CORRECTA).sum() + (tipos == OMITIDA).sum()
    desv = ev[tipos == CORRECTA, 3]
    assert ((np.abs(desv) == 0) | ((np.abs(desv) >= 60) & (np.abs(desv) <= 300))).all()


def test_omitidas_no_se_solapan_con_otra_nota_de_la_misma_tecla():
    rng = np.random.default_rng(1)
    tocadas = np.array([(60 + (i % 3) * 2, i * 0.3, i * 0.3 + 0.9) for i in range(150)], float)
    _, ev = simular_partitura(tocadas, rng, p_omit=0.3, p_agr=0, p_desv=0)
    for _, p, on, _, dur in ev[ev[:, 0] == OMITIDA]:
        mismas = tocadas[tocadas[:, 0] == p]
        assert not ((mismas[:, 1] < on + dur) & (on < mismas[:, 2])).any()


def test_etiquetas_y_entradas_coinciden():
    """En 'omitida' la partitura marca 1 y el video ~0; en 'agregada' al revés."""
    cfg = cfg_chica(**{"datos.detector": "simple", "simulacion.p_omit": 0.2, "simulacion.p_agr": 0.2})
    g = armar_grabaciones(cfg)["train"][0]
    ds = Ventanas([g], cfg, True, semilla=3)
    X, est, _, _ = ds.datos[0]
    V, S = X[:, RAMAS["video"]], X[:, RAMAS["partitura"]]
    assert S[est == OMITIDA].mean() > 0.9 and V[est == OMITIDA].mean() < 0.3
    assert S[est == AGREGADA].mean() < 0.1 and V[est == AGREGADA].mean() > 0.7


def test_desviacion_solo_en_el_inicio():
    ev = np.array([(CORRECTA, 60, 0.4, 120.0, 0.4)])
    est, dev, m = etiquetas_completas(ev, 30)
    k = 60 - LA0
    assert est[10:20, k].tolist() == [CORRECTA] * 10
    assert m.sum() == 1 and m[10, k] == 1 and dev[10, k] == pytest.approx(1.2)


# ------------------------------------------------------------------ datos sintéticos y ventanas
def test_detector_calibrado_cerca_de_lo_publicado():
    rng = np.random.default_rng(0)
    fv, fa = [], []
    for i in range(4):
        g = grabacion_sintetica(rng, i, perfil="adulto", detector="calibrado")
        frame, onset = notas_a_roll(g["tocadas"], g["T"])
        fv.append(f1_binario(frame > 0, g["V"] > 0.5))
        fa.append(f1_onsets(onset, g["A"]))
    assert 0.87 < np.mean(fv) < 0.94  # V2N: 0.909
    assert 0.94 < np.mean(fa) < 0.99  # CRNN: 0.967


def test_desplazar():
    x = np.arange(5)[:, None].astype(float)
    assert desplazar(x, 2)[:, 0].tolist() == [0, 0, 0, 1, 2]
    assert desplazar(x, -1)[:, 0].tolist() == [1, 2, 3, 4, 0]


def test_ventanas_forma_y_resorteo():
    cfg = cfg_chica()
    sp = armar_grabaciones(cfg)
    tr = Ventanas(sp["train"], cfg, True, semilla=1)
    X, est, dev, m = tr[0]
    assert X.shape == (50, 264) and est.shape == (50, 88) and dev.shape == m.shape == (50, 88)
    est0 = tr.datos[0][1].copy()
    tr.nueva_epoca(1)
    assert not np.array_equal(est0, tr.datos[0][1])  # errores nuevos en cada época
    va = Ventanas(sp["valid"], cfg, False, semilla=1)
    e0 = va.datos[0][1].copy()
    va.nueva_epoca(5)
    assert np.array_equal(e0, va.datos[0][1])  # valid fijo


def test_splits_reproducibles_y_distintos():
    cfg = cfg_chica()
    a, b = armar_grabaciones(cfg), armar_grabaciones(cfg)
    assert np.array_equal(a["train"][0]["V"], b["train"][0]["V"])
    assert not np.array_equal(a["train"][0]["tocadas"][:5], a["valid"][0]["tocadas"][:5])


# ------------------------------------------------------------------ métricas
def test_f1_por_clase_perfecto_y_macro():
    y = np.array([0, 1, 2, 3, 1])
    f = f1_por_clase(y, y)
    assert f1_macro(f) == 1.0
    f = f1_por_clase(y, np.zeros_like(y))
    assert f1_macro(f) == 0.0


def test_mae_ms_con_mascara():
    real = np.array([[1.0, 0.0, 2.0]])
    pred = np.array([[0.5, 9.0, 2.0]])
    m = np.array([[1, 0, 1]])
    assert mae_ms(pred, real, m) == pytest.approx(25.0)
    assert mae_ms(pred, real, m, solo_desde_ms=150) == pytest.approx(0.0)


def test_avisos_y_emparejamiento():
    est = np.zeros((20, 88), int)
    est[2:8, 10] = OMITIDA
    est[12:13, 11] = AGREGADA  # tramo de 1 paso
    dev = np.zeros((20, 88))
    av = avisos(est, dev)
    assert ("omitida", 10, 2) in av and ("agregada", 11, 12) in av
    assert ("agregada", 11, 12) not in avisos(est, dev, min_pasos=2)
    r = emparejar_avisos([("omitida", 10, 3)], [("omitida", 10, 2), ("agregada", 5, 0)], tol_pasos=2)
    assert r["omitida"]["f1"] == 1.0 and r["global"]["recall"] == 0.5


def test_regla_con_entradas_perfectas():
    cfg = cfg_chica(**{"datos.detector": "simple", "simulacion.p_desv": 0.0})
    ds = Ventanas(armar_grabaciones(cfg)["valid"], cfg, False, semilla=0)
    X, est, _, _ = ds.datos[0]
    pred, _ = predecir_regla(X)
    assert f1_macro(f1_por_clase(est, pred)) > 0.9


# ------------------------------------------------------------------ reporte
def test_compas_y_tiempo():
    assert compas_y_tiempo(2.0, 120) == (2, 1.0)  # pulso 4 -> compás 2, tiempo 1
    assert compas_y_tiempo(0.75, 120) == (1, 2.5)


def test_reporte_y_nombres():
    assert nombre_nota(60 - LA0) == "Do4" and nombre_nota(0) == "La0"
    est = np.zeros((10, 88), int)
    est[0:4, 60 - LA0] = OMITIDA
    est[5:8, 62 - LA0] = CORRECTA
    dev = np.zeros((10, 88))
    dev[5, 62 - LA0] = 120
    lineas = reportar_errores(est, dev, inicio_paso=50, bpm=120)
    assert len(lineas) == 2 and "Do4: omitida" in lineas[0] and "120 ms tarde" in lineas[1]


# ------------------------------------------------------------------ configuración y registro
def test_config_rechaza_claves_desconocidas():
    with pytest.raises(KeyError):
        C.desde_dict({"modelo": {"oclto": 3}})


def test_config_cambios_y_tipos(tmp_path):
    p = tmp_path / "c.yaml"
    p.write_text("entrenamiento:\n  lr: 1e-3\nmodelo:\n  entradas: [partitura]\n")
    cfg = C.cargar(p, {"modelo.oculto": 64})
    assert cfg.entrenamiento.lr == pytest.approx(1e-3) and isinstance(cfg.entrenamiento.lr, float)
    assert cfg.modelo.entradas == ("partitura",) and cfg.modelo.oculto == 64
    assert cfg.huella() != C.Config().huella()


def test_config_base_del_repo_es_valida():
    C.cargar("configs/base.yaml")


def test_registro_une_columnas(tmp_path):
    p = tmp_path / "r.csv"
    anotar(p, {"a": 1})
    anotar(p, {"a": 2, "b": {"x": 1}})
    filas = leer(p)
    assert [f["a"] for f in filas] == ["1", "2"] and filas[0]["b"] == "" and filas[1]["b"] == '{"x": 1}'


def test_todos_los_barridos_son_validos():
    import glob

    from asistente.experimento import variantes_de_barrido

    for ruta in sorted(glob.glob("configs/E*.yaml")):
        b = C.leer_yaml(ruta)
        assert b.get("pregunta") and b.get("hipotesis"), f"{ruta}: falta pregunta o hipótesis"
        base = C.aplicar_cambios(C.leer_yaml("configs/base.yaml"), b.get("comunes") or {})
        for cambios in variantes_de_barrido(b).values():
            C.desde_dict(C.aplicar_cambios(base, cambios))
