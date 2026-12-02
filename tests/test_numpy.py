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
    # 1.99 s a 120 BPM = pulso 3.98: sin redondeo es "tiempo 4.98" del compás 1; con semicorcheas, compás 2
    assert compas_y_tiempo(1.99, 120)[0] == 1
    assert compas_y_tiempo(1.99, 120, resolucion=0.25) == (2, 1.0)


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


# ------------------------------------------------------------------ modo metrónomo (desde_partitura)
def test_ejercicio_en_rejilla_y_sin_cruzar_barras():
    from asistente.sintetico import PERFILES, generar_ejercicio

    rng = np.random.default_rng(0)
    for _ in range(5):
        part, bpm, compas = generar_ejercicio(rng, PERFILES["nino"], 30)
        pulsos_ini = part[:, 1] * bpm / 60
        pulsos_fin = part[:, 2] * bpm / 60
        assert np.allclose(pulsos_ini * 2, np.round(pulsos_ini * 2))  # inicios en corcheas
        assert compas in (2, 3, 4)
        melodia = part[part[:, 0] >= 48]
        barra_ini = np.floor(melodia[:, 1] * bpm / 60 / compas + 1e-9)
        barra_fin = np.floor(melodia[:, 2] * bpm / 60 / compas - 1e-9)
        assert (barra_ini == barra_fin).all() and (pulsos_fin > pulsos_ini).all()


def test_simular_interpretacion_coherente():
    from asistente.partitura import simular_interpretacion

    rng = np.random.default_rng(2)
    part = np.array([(60 + (i % 5), i * 0.5, i * 0.5 + 0.45) for i in range(300)], float)
    toc, ev = simular_interpretacion(part, rng, p_omit=0.1, p_agr=0.1, p_desv=0.0, jitter_ms=20, deriva_ms=0)
    tipos = ev[:, 0].astype(int)
    assert len(toc) == (tipos == CORRECTA).sum() + (tipos == AGREGADA).sum()
    dev = ev[tipos == CORRECTA, 3]
    assert 14 < dev.std() < 26  # el jitter respecto al clic queda en la etiqueta
    omitidas = ev[tipos == OMITIDA]
    for _, p, on, _, _ in omitidas:  # una omitida no se tocó
        assert not ((toc[:, 0] == p) & (np.abs(toc[:, 1] - on) < 0.01)).any()


def test_acordes_comparten_la_deriva():
    from asistente.partitura import simular_interpretacion

    rng = np.random.default_rng(3)
    part = np.array([(60, 1.0, 1.4), (64, 1.0, 1.4), (67, 1.0, 1.4)], float)
    _, ev = simular_interpretacion(part, rng, 0, 0, 0, jitter_ms=0.0, deriva_ms=50.0)
    assert np.allclose(ev[:, 3], ev[0, 3]) and abs(ev[0, 3]) > 0


def test_canales_pulso():
    from asistente.sintetico import canales_pulso

    P = canales_pulso(100, 0.04, 60, 3)  # un clic por segundo = cada 25 pasos; compás cada 3 clics
    assert np.nonzero(P[:, 0])[0].tolist() == [0, 25, 50, 75]
    assert np.nonzero(P[:, 1])[0].tolist() == [0, 75]
    assert canales_pulso(10, 0.04, None, None).sum() == 0


def test_modo_metronomo_ventanas_y_pulso():
    cfg = cfg_chica(
        **{"simulacion.modo": "desde_partitura", "modelo.entradas": ["video", "audio", "partitura", "pulso"]}
    )
    sp = armar_grabaciones(cfg)
    assert "partitura" in sp["train"][0] and sp["train"][0]["compas"] in (2, 3, 4)
    tr = Ventanas(sp["train"], cfg, True, semilla=1)
    X, est, _, _ = tr[0]
    assert X.shape == (50, 266) and est.shape == (50, 88)
    v0 = tr.datos[0][0][:, RAMAS["video"]].copy()
    tr.nueva_epoca(1)
    assert not np.array_equal(v0, tr.datos[0][0][:, RAMAS["video"]])  # lo tocado se vuelve a sortear


def test_pianovam_no_admite_modo_metronomo():
    cfg = cfg_chica(**{"simulacion.modo": "desde_partitura", "datos.fuente": "pianovam_midi"})
    with pytest.raises(ValueError):
        armar_grabaciones(cfg)


# ------------------------------------------------------------------ desviación anclada en la partitura (E11)
def test_etiqueta_desviacion_ancla_partitura():
    ev = np.array([(CORRECTA, 60, 0.52, 120.0, 0.4)])  # tocada en 0.52 s, 120 ms tarde -> escrita en 0.40 s
    k = 60 - LA0
    _, dev_t, m_t = etiquetas_completas(ev, 40, ancla="tocado")
    _, dev_p, m_p = etiquetas_completas(ev, 40, ancla="partitura")
    assert m_t[13, k] == 1 and m_p[10, k] == 1 and m_t.sum() == m_p.sum() == 1
    assert dev_t[13, k] == dev_p[10, k] == pytest.approx(1.2)
    with pytest.raises(ValueError):
        etiquetas_completas(ev, 40, ancla="otra")


def test_avisos_leidos_en_inicios_de_partitura():
    from asistente.metricas import inicios_partitura

    S = np.zeros((30, 88))
    S[5:15, 3] = 1  # nota tardía: escrita en 5, tocada en 8
    S[18:25, 4] = 1  # nota omitida
    assert np.argwhere(inicios_partitura(S)).tolist() == [[5, 3], [18, 4]]
    est = np.zeros((30, 88), int)
    est[5:8, 3] = OMITIDA  # en los primeros pasos la tardía parece omitida...
    est[8:18, 3] = CORRECTA  # ...pero la mayor parte de su duración escrita se toca
    est[18:25, 4] = OMITIDA
    dev = np.zeros((30, 88))
    dev[5, 3], dev[18, 4] = 120.0, 90.0
    av = avisos(est, dev, 50, partitura=S)
    assert ("tarde", 3, 5) in av  # el error corregido: antes este aviso se perdía
    assert not any(t in ("tarde", "temprano") and k == 4 for t, k, _ in av)  # omitida: sin aviso de desviación


def test_regla_escribe_desviacion_en_el_ancla():
    X = np.zeros((30, 264), np.float32)
    k = 10
    X[5:12, RAMAS["partitura"].start + k] = 1  # escrita en el paso 5
    X[8:15, RAMAS["video"].start + k] = 1
    X[8, RAMAS["audio"].start + k] = 0.9  # tocada en el paso 8 (120 ms tarde)
    _, d_t = predecir_regla(X, ancla="tocado")
    _, d_p = predecir_regla(X, ancla="partitura")
    assert d_t[8, k] == pytest.approx(1.2) and d_p[5, k] == pytest.approx(1.2)


# ------------------------------------------------------------------ reporte híbrido
def test_reporte_hibrido_texto_y_resumen():
    from asistente.reporte import reporte_hibrido, resumen, texto_reporte

    T, bpm = 100, 75.0  # 75 BPM: un pulso cada 0.8 s = 20 pasos
    X = np.zeros((T, 264), np.float32)
    est = np.zeros((T, 88), int)
    S = RAMAS["partitura"].start
    k_ok, k_tarde, k_omit, k_agr = 39, 41, 43, 45  # Do4, Re4, Mi4, Fa#4
    X[0:15, S + k_ok] = 1  # compás 1, tiempo 1: bien
    X[0, RAMAS["audio"].start + k_ok] = 0.9
    est[0:15, k_ok] = CORRECTA
    X[20:35, S + k_tarde] = 1  # tiempo 2: escrita en 20, tocada en 23 (120 ms tarde)
    X[23, RAMAS["audio"].start + k_tarde] = 0.9
    est[23:38, k_tarde] = CORRECTA
    X[40:55, S + k_omit] = 1  # tiempo 3: no se toca
    est[40:55, k_omit] = OMITIDA
    est[90:96, k_agr] = AGREGADA  # compás 2 (paso 90 = 3.6 s = pulso 4.5): de más
    av = reporte_hibrido(est, X, bpm, pulsos_compas=4, ms="regla")  # los ms de la regla (E11-E14)
    assert [(a.tipo, a.nota, a.compas) for a in av] == [
        ("tarde", "Re4", 1),
        ("omitida", "Mi4", 1),
        ("agregada", "Fa#4", 2),
    ]
    assert av[0].ms == pytest.approx(120) and av[0].tiempo == pytest.approx(2.0)
    res = resumen(av, X[:, RAMAS["partitura"]])
    assert res == dict(escritas=3, bien=1, omitida=1, agregada=1, tarde=1, temprano=0)
    txt = texto_reporte(av, res, bpm, 4)
    assert "Re4: 120 ms tarde" in txt and "Mi4: no se tocó" in txt and "Compás 2:" in txt
    assert "Bien: 1" in txt


def test_reporte_sin_errores():
    from asistente.reporte import resumen, texto_reporte

    S = np.zeros((10, 88))
    S[0:5, 39] = 1
    assert "¡Sin errores!" in texto_reporte([], resumen([], S), 60.0)


# ------------------------------------------------------------------ avisos por nota escrita (E14)
def test_avisos_por_nota_quita_repeticiones():
    from asistente.metricas import avisos_por_nota

    T = 80
    S = np.zeros((T, 88))
    est = np.zeros((T, 88), int)
    dev = np.zeros((T, 88))
    # Nota 1 (tecla 10): escrita 10-20, tocada antes (7-17). La red marca 'agregada' en 7-9 y 'correcta' después.
    S[10:20, 10] = 1
    est[7:10, 10] = AGREGADA
    est[10:17, 10] = CORRECTA
    dev[10, 10] = -120.0
    # Nota 2 (tecla 20): bordes inestables, omitida/correcta alternadas; mayoría tocada; desviación 70 ms.
    S[30:40, 20] = 1
    est[30:40, 20] = CORRECTA
    est[30:32, 20] = OMITIDA
    est[35:37, 20] = OMITIDA
    dev[30, 20] = 70.0
    # Nota 3 (tecla 30): no se toca.
    S[50:58, 30] = 1
    est[50:58, 30] = OMITIDA
    # Nota de más real (tecla 40, sin nota escrita cerca), partida en dos tramos con un hueco de 1 paso.
    est[60:63, 40] = AGREGADA
    est[64:67, 40] = AGREGADA
    av = sorted(avisos_por_nota(est, dev, S, 50))
    assert av == sorted([("temprano", 10, 10), ("tarde", 20, 30), ("omitida", 30, 50), ("agregada", 40, 60)])
    # Por tramos, la misma situación da avisos repetidos
    por_tramos = avisos(est, dev, 50, partitura=S)
    assert len(por_tramos) > len(av)


def test_unir_registros(tmp_path):
    import subprocess
    import sys

    a, b = tmp_path / "a.csv", tmp_path / "b.csv"
    base = dict(fecha="1", experimento="E", variante="v", semilla="1", commit="x")
    anotar(a, base)
    anotar(b, base)
    anotar(b, {**base, "semilla": "2", "gpu": "T4"})
    r = subprocess.run(
        [sys.executable, "scripts/unir_registros.py", str(b), "--registro", str(a)],
        capture_output=True,
        text=True,
        env={"PYTHONPATH": "src"},
    )
    assert "1 filas nuevas" in r.stdout
    assert [f["semilla"] for f in leer(a)] == ["1", "2"] and leer(a)[1]["gpu"] == "T4"


# ------------------------------------------------------------------ red sola contra híbrido (E19-E20)
def test_reanclar_lleva_los_ms_al_inicio_escrito():
    from asistente.metricas import reanclar_en_partitura

    T = 40
    S = np.zeros((T, 88))
    S[10:20, 5] = 1  # nota escrita en el paso 10
    S[30:35, 6] = 1  # otra nota escrita, sin inicio tocado cerca
    estado = np.zeros((T, 88), int)
    estado[13:22, 5] = CORRECTA  # la red la ve empezar 3 pasos tarde (120 ms)
    dev = np.zeros((T, 88), np.float32)
    dev[13, 5] = 1.2  # y su cabeza de desviación dice +120 ms ahí (ancla tocada)
    dev[30, 6] = 9.0  # valor suelto fuera de un inicio predicho: no debe usarse
    r = reanclar_en_partitura(estado, dev, S)
    assert r[10, 5] == np.float32(1.2) and r[30, 6] == 0 and np.count_nonzero(r) == 1
    estado2 = np.zeros((T, 88), int)
    estado2[25:30, 5] = CORRECTA  # inicio a 15 pasos: fuera del radio de 8
    assert reanclar_en_partitura(estado2, dev, S)[10, 5] == 0


def test_fuente_que_no_alcanza_pasa_el_faltante(monkeypatch):
    from asistente import datos

    def falsa(fuente, cfg, pedido):
        tope = 3 if fuente == "pianovam_midi" else 100
        return {s: [fuente] * min(k, tope) for s, k in pedido.items()}

    monkeypatch.setattr(datos, "_interpretaciones_reales", falsa)
    cfg = C.desde_dict(
        {
            "datos": {"fuente": "pianovam_midi+maestro_midi", "n_train": 10, "n_valid": 2, "n_test": 4},
            "simulacion": {"modo": "desde_tocado"},
        }
    )
    sp = datos.armar_grabaciones(cfg)
    assert sp["train"].count("pianovam_midi") == 3 and sp["train"].count("maestro_midi") == 7
    assert sp["valid"] == ["pianovam_midi", "maestro_midi"]  # sin faltante, partes iguales como antes


def test_reporte_con_ms_promediados():
    """E21: con los ms promediados, una desviación que solo inventa la red no llega al estudiante."""
    from asistente.metricas import avisos_por_nota, combinar_ms
    from asistente.reporte import reporte_hibrido

    T = 60
    X = np.zeros((T, 264), np.float32)
    est = np.zeros((T, 88), int)
    S, A = RAMAS["partitura"].start, RAMAS["audio"].start
    k_ok, k_tarde = 39, 41
    X[0:15, S + k_ok] = 1  # tocada a tiempo: la regla ve 0 ms
    X[0, A + k_ok] = 0.9
    est[0:15, k_ok] = CORRECTA
    X[20:35, S + k_tarde] = 1  # tocada 120 ms tarde: la regla ve 120 ms
    X[23, A + k_tarde] = 0.9
    est[23:38, k_tarde] = CORRECTA
    dev_red = np.zeros((T, 88), np.float32)
    dev_red[0, k_ok] = 0.6  # la red inventa 60 ms en la nota a tiempo
    dev_red[20, k_tarde] = 1.4  # y ve 140 ms en la tarde
    solo_red = reporte_hibrido(est, X, 75.0, dev_red=dev_red, ms="red")
    prom = reporte_hibrido(est, X, 75.0, dev_red=dev_red)  # "promedio" por defecto
    assert {(a.tipo, a.nota) for a in solo_red} == {("tarde", "Do4"), ("tarde", "Re4")}
    assert [(a.tipo, a.nota) for a in prom] == [("tarde", "Re4")]  # (60 + 0) / 2 = 30 ms: sin aviso
    assert prom[0].ms == pytest.approx(130)  # (140 + 120) / 2
    # lo mismo que mide la evaluación de E21 (avisos por nota con los ms combinados)
    _, dev_regla = predecir_regla(X, ancla="partitura")
    ref = avisos_por_nota(est, combinar_ms(dev_red, dev_regla, "promedio") * 100, X[:, S : S + 88])
    assert [(a.tipo, a.tecla, a.paso) for a in prom] == ref
    with pytest.raises(ValueError):
        reporte_hibrido(est, X, 75.0)  # el promedio necesita los ms de la red


# ------------------------------------------------------------------ E22: nota muy desviada en vez de "no se tocó"
def test_reubicar_omitidas():
    from asistente.metricas import avisos_por_nota, reubicar_omitidas

    T, k = 60, 40
    S = np.zeros((T, 88))
    S[20:35, k] = 1  # escrita en el paso 20
    est = np.zeros((T, 88), int)
    est[20:35, k] = OMITIDA  # la red no la ve en su lugar...
    est[13:19, k] = AGREGADA  # ...y ve una nota "de más" 7 pasos antes: se tocó 280 ms antes
    dev = np.zeros((T, 88), np.float32)
    regla = np.zeros((T, 88), np.float32)
    regla[20, k] = -2.8  # la regla encontró el pico de audio 280 ms antes del inicio escrito
    assert avisos_por_nota(est, dev * 100, S) == [("omitida", k, 20), ("agregada", k, 13)]
    e2, d2 = reubicar_omitidas(est, dev, regla, S, "estricta")
    assert avisos_por_nota(e2, d2 * 100, S) == [("temprano", k, 20)]  # un solo aviso, con los ms de la regla
    assert d2[20, k] == np.float32(-2.8) and est[20, k] == OMITIDA  # no toca las entradas
    sin_agr = est.copy()
    sin_agr[13:19, k] = 0
    assert np.array_equal(reubicar_omitidas(sin_agr, dev, regla, S, "estricta")[0], sin_agr)
    assert avisos_por_nota(*(lambda e, d: (e, d * 100))(*reubicar_omitidas(sin_agr, dev, regla, S, "amplia")), S) == [
        ("temprano", k, 20)
    ]
    assert np.array_equal(reubicar_omitidas(est, dev, np.zeros_like(regla), S, "amplia")[0], est)  # sin pico: nada
    assert reubicar_omitidas(est, dev, regla, S, "no")[0] is est
    with pytest.raises(ValueError):
        reubicar_omitidas(est, dev, regla, S, "otra")


def test_texto_marca_muy_desviada():
    from asistente.reporte import Aviso

    assert (
        Aviso("temprano", 39, 0, 0.0, 1, 3.0, -280.0).texto() == "tiempo 3 · Do4: 280 ms antes de tiempo (muy desviada)"
    )
    assert Aviso("tarde", 39, 0, 0.0, 1, 3.0, 120.0).texto() == "tiempo 3 · Do4: 120 ms tarde"


# ------------------------------------------------------------------ E23: notas repetidas de la misma tecla
def test_emparejar_1d_uno_a_uno():
    from asistente.metricas import _emparejar_1d

    # dos notas escritas (10 y 20) y un solo golpe en 17: la regla de siempre se lo daría a las dos
    assert _emparejar_1d([10, 20], [17], radio=8) == {20: 17}
    assert _emparejar_1d([10, 20], [12, 19], radio=8) == {10: 12, 20: 19}
    assert _emparejar_1d([10], [30], radio=8) == {}  # fuera del radio
    assert _emparejar_1d([10, 14], [11, 13], radio=8) == {10: 11, 14: 13}  # sin cruzar parejas


def test_regla_emparejada_no_presta_golpes():
    from asistente.metricas import aplicar_emparejamiento, regla_emparejada

    T, k = 60, 40
    S = np.zeros((T, 88))
    S[10:16, k] = 1  # Mi4 escrito en 10 (no se toca)
    S[20:26, k] = 1  # Mi4 escrito en 20, tocado 3 pasos antes (120 ms)
    S[40:46, k + 2] = 1  # otra tecla, sin conflicto: tocada 2 pasos tarde
    A = np.zeros((T, 88))
    A[17, k] = 0.9
    A[42, k + 2] = 0.9
    _, d_vieja = predecir_regla(np.hstack([np.zeros((T, 88)), A, S]).astype(np.float32), ancla="partitura")
    assert d_vieja[10, k] == pytest.approx(2.8) and d_vieja[20, k] == pytest.approx(-1.2)  # el golpe se usa dos veces
    dev, conf, perd = regla_emparejada(A, S)
    assert dev[20, k] == pytest.approx(-1.2) and dev[10, k] == 0  # el golpe es de la nota en 20
    assert conf[10, k] and conf[20, k] and perd[10, k] and not perd[20, k]
    assert dev[40, k + 2] == pytest.approx(0.8) and not conf[40, k + 2]  # sin conflicto: como la regla
    comb = np.zeros((T, 88), np.float32)
    comb[10, k], comb[20, k] = 2.0, -0.5  # p. ej. el promedio con la red
    p = aplicar_emparejamiento(comb, dev, conf, perd, "perdedoras")
    assert p[10, k] == 0 and p[20, k] == pytest.approx(-0.5)
    c = aplicar_emparejamiento(comb, dev, conf, perd, "conflictos")
    assert c[10, k] == 0 and c[20, k] == pytest.approx(-1.2)
    assert aplicar_emparejamiento(comb, dev, conf, perd, "no") is comb
    with pytest.raises(ValueError):
        aplicar_emparejamiento(comb, dev, conf, perd, "otro")


def test_reporte_con_emparejamiento():
    """El reporte con emparejar: la nota escrita que no se tocó ya no recibe los ms del golpe de su vecina."""
    from asistente.reporte import reporte_hibrido

    T, k = 60, 40
    X = np.zeros((T, 264), np.float32)
    S, A = RAMAS["partitura"].start, RAMAS["audio"].start
    X[10:16, S + k] = 1
    X[20:26, S + k] = 1
    X[17, A + k] = 0.9
    est = np.zeros((T, 88), int)
    est[10:16, k] = CORRECTA  # la red se equivoca: cree que la primera también se tocó
    est[17:26, k] = CORRECTA
    sin = reporte_hibrido(est, X, 75.0, ms="regla", reubicar="no", emparejar="no")
    con = reporte_hibrido(est, X, 75.0, ms="regla", reubicar="no")  # "perdedoras", por defecto
    assert [(a.tipo, a.paso) for a in sin] == [("tarde", 10), ("temprano", 20)]  # 280 ms tarde, prestado
    assert [(a.tipo, a.paso, round(a.ms)) for a in con] == [("temprano", 20, -120)]


# ------------------------------------------------------------------ E24: avisos "de más" con respaldo del audio
def test_golpes_emparejados_y_filtrar_agregadas():
    from asistente.metricas import avisos_por_nota, filtrar_agregadas, golpes_emparejados

    T, k = 60, 40
    S = np.zeros((T, 88))
    S[20:26, k] = 1  # Mi4 escrito en 20, tocado a tiempo
    A = np.zeros((T, 88))
    A[20, k] = 0.9  # su golpe
    A[26, k] = 0.9  # otro golpe 6 pasos después: una nota de más real, cerca de la escrita
    A[45, k + 3] = 0.9  # nota de más en otra tecla, lejos de todo
    G = golpes_emparejados(A, S)
    assert G[20, k] == 2 and G[26, k] == 1 and G[45, k + 3] == 1 and G.sum() == 4
    est = np.zeros((T, 88), int)
    est[20:26, k] = CORRECTA
    est[26:30, k] = AGREGADA  # la red ve la nota de más (con golpe libre)
    est[45:48, k + 3] = AGREGADA  # con golpe libre, lejos
    est[50:52, k + 5] = AGREGADA  # sin golpe: ruido del video
    dev = np.zeros((T, 88))
    # filtro de E14: borra la nota de más real (cae a <= 8 pasos de la escrita) y deja el ruido
    assert sorted(avisos_por_nota(est, dev, S)) == [("agregada", k + 3, 45), ("agregada", k + 5, 50)]
    e1 = filtrar_agregadas(est, G, "golpe_libre")
    assert sorted(avisos_por_nota(e1, dev, S, filtrar_cercanas=False)) == [("agregada", k, 26), ("agregada", k + 3, 45)]
    e2 = filtrar_agregadas(est, G, "emparejado", partitura=S)  # sin golpe: decide la distancia (lejos: se queda)
    assert sorted(avisos_por_nota(e2, dev, S, filtrar_cercanas=False)) == [
        ("agregada", k, 26),
        ("agregada", k + 3, 45),
        ("agregada", k + 5, 50),
    ]
    e3 = filtrar_agregadas(est, G, "exigir_golpe")
    assert sorted(avisos_por_nota(e3, dev, S)) == [("agregada", k + 3, 45)]
    corrida = est.copy()
    corrida[20:26, k] = OMITIDA
    corrida[26:30, k] = 0
    corrida[17:20, k] = AGREGADA  # la escrita tocada 3 pasos antes: su golpe está emparejado con ella
    A2 = np.zeros((T, 88))
    A2[17, k] = 0.9
    e4 = filtrar_agregadas(corrida, golpes_emparejados(A2, S), "emparejado", partitura=S)
    assert not (e4[:, k] == AGREGADA).any()  # no es una nota de más: es la escrita, corrida
    assert filtrar_agregadas(est, G, "radio") is est
    with pytest.raises(ValueError):
        filtrar_agregadas(est, G, "otro")
    with pytest.raises(ValueError):
        filtrar_agregadas(est, G, "emparejado")  # necesita la partitura
