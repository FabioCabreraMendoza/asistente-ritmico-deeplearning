"""Pruebas del modelo y el entrenamiento (CPU, segundos). Se saltan si torch no está instalado."""

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from asistente import config as C  # noqa: E402
from asistente.datos import Ventanas, armar_grabaciones  # noqa: E402
from asistente.entrenamiento import (  # noqa: E402
    entrenar,
    evaluar_completo,
    inicios_ventanas,
    perdida,
    predecir_grabacion,
)
from asistente.modelo import AsistenteRitmo  # noqa: E402


def cfg_chica(**cambios):
    base = {"datos": {"n_train": 2, "n_valid": 1, "n_test": 1, "dur_s": 8}, "entrenamiento": {"epocas": 2}}
    return C.desde_dict(C.aplicar_cambios(base, cambios))


@pytest.mark.parametrize("tipo,bidir", [("gru", True), ("gru", False), ("lstm", True), ("mlp", True)])
def test_formas_de_salida(tipo, bidir):
    m = AsistenteRitmo(C.Modelo(tipo=tipo, bidireccional=bidir, oculto=16, capas=2))
    est, dev = m(torch.randn(3, 50, 264))
    assert est.shape == (3, 50, 88, 4) and dev.shape == (3, 50, 88)


def test_rama_apagada_no_influye():
    m = AsistenteRitmo(C.Modelo(oculto=16, entradas=("partitura",))).eval()
    x = torch.randn(1, 50, 264)
    x2 = x.clone()
    x2[:, :, :176] = torch.randn(1, 50, 176)  # cambiar video y audio
    assert torch.allclose(m(x)[0], m(x2)[0])


def test_gru_unidireccional_es_causal():
    m = AsistenteRitmo(C.Modelo(oculto=16, bidireccional=False)).eval()
    x = torch.randn(1, 50, 264)
    x2 = x.clone()
    x2[:, 30:] = torch.randn(1, 20, 264)
    assert torch.allclose(m(x)[0][:, :30], m(x2)[0][:, :30])


def test_focal_con_gamma_cero_es_entropia_ponderada():
    lg = torch.randn(2, 5, 88, 4)
    est = torch.randint(0, 4, (2, 5, 88))
    w = torch.tensor([1.0, 2.0, 3.0, 4.0])
    z = torch.zeros(2, 5, 88)
    l, le, _ = perdida(lg, z, est, z, z, w, gamma=0.0)
    ref = torch.nn.functional.cross_entropy(lg.reshape(-1, 4), est.reshape(-1), weight=w)
    assert torch.allclose(le, ref, atol=1e-6)
    _, le2, _ = perdida(lg, z, est, z, z, w, gamma=2.0)
    assert le2 < le


def test_inicios_ventanas_cubren_todo():
    for T in (50, 51, 74, 75, 130):
        ini = inicios_ventanas(T, 50, 25)
        cubierto = np.zeros(T, bool)
        for s in ini:
            cubierto[s : s + 50] = True
        assert cubierto.all() and ini[-1] + 50 == T


def test_prediccion_por_grabacion():
    m = AsistenteRitmo(C.Modelo(oculto=16))
    prob, dev = predecir_grabacion(m, np.random.rand(130, 264).astype(np.float32), 50, 25, "cpu")
    assert prob.shape == (130, 88, 4) and np.allclose(prob.sum(-1), 1, atol=1e-5) and dev.shape == (130, 88)


@pytest.mark.parametrize("tipo", ["gru", "regla"])
def test_entrenamiento_de_punta_a_punta(tipo):
    cfg = cfg_chica(
        **{
            "modelo.tipo": tipo,
            "aumentos.apagar_rama_p": 0.5,
            "aumentos.desfase_av_ms": 80,
            "aumentos.ruido": 0.05,
            "entrenamiento.gamma_focal": 1.0,
        }
    )
    sp = armar_grabaciones(cfg)
    pred, historia, info = entrenar(cfg, sp, registrar=lambda *_: None)
    assert len(historia) == (2 if tipo == "gru" else 0)
    ds = Ventanas(sp["test"], cfg, False, semilla=0)
    r = evaluar_completo(pred, ds.datos, cfg, "test")
    assert 0 <= r["test_f1_macro"] <= 1 and "test_f1_macro_sin_video" in r


def test_modelo_con_rama_pulso():
    m = AsistenteRitmo(C.Modelo(oculto=16, entradas=("video", "audio", "partitura", "pulso")))
    est, _ = m(torch.randn(2, 50, 266))
    assert est.shape == (2, 50, 88, 4)


def test_entrenamiento_modo_metronomo_con_pulso():
    cfg = cfg_chica(
        **{"simulacion.modo": "desde_partitura", "modelo.entradas": ["video", "audio", "partitura", "pulso"]}
    )
    pred, historia, _ = entrenar(cfg, armar_grabaciones(cfg), registrar=lambda *_: None)
    assert len(historia) == 2


# ------------------------------------------------------------------ salida de desviación por intervalos (E11)
def test_objetivo_intervalos_recupera_el_valor():
    from asistente.entrenamiento import objetivo_intervalos

    centros = torch.arange(-400, 401, 20.0) / 100
    dev = torch.tensor([1.2, 1.3, -0.07, 9.0])  # 120, 130, -7 ms y 900 ms (se recorta a 400)
    q = objetivo_intervalos(dev, centros)
    assert torch.allclose(q.sum(-1), torch.ones(4))
    assert torch.allclose((q * centros).sum(-1), torch.tensor([1.2, 1.3, -0.07, 4.0]), atol=1e-5)
    assert (q > 1e-4).sum(-1).tolist() == [1, 2, 2, 1]  # 1e-4: el redondeo de float32 deja restos de ~1e-7


def test_modelo_con_salida_por_intervalos():
    m = AsistenteRitmo(C.Modelo(oculto=16, salida_dev="intervalos", dev_max_ms=400, dev_paso_ms=20))
    est, dv = m(torch.randn(2, 50, 264))
    assert est.shape == (2, 50, 88, 4) and dv.shape == (2, 50, 88, 41)
    val = m.desviacion(dv)
    assert val.shape == (2, 50, 88) and val.abs().max() <= 4.0 + 1e-5
    z = torch.zeros(2, 50, 88)
    m_ = torch.zeros(2, 50, 88)
    m_[0, 3, 5] = 1
    total, _, l_dev = perdida(
        est, dv, torch.zeros(2, 50, 88, dtype=torch.long), z + 1.2, m_, torch.ones(4), centros=m.centros
    )
    assert torch.isfinite(total) and l_dev > 0


@pytest.mark.parametrize(
    "salida,ancla", [("intervalos", "partitura"), ("regresion", "partitura"), ("intervalos", "tocado")]
)
def test_entrenamiento_con_salida_y_ancla(salida, ancla):
    cfg = cfg_chica(**{"simulacion.modo": "desde_partitura", "modelo.salida_dev": salida, "modelo.ancla_dev": ancla})
    sp = armar_grabaciones(cfg)
    pred, historia, _ = entrenar(cfg, sp, registrar=lambda *_: None)
    ds = Ventanas(sp["test"], cfg, False, semilla=0)
    r = evaluar_completo(pred, ds.datos, cfg, "test")
    assert len(historia) == 2 and np.isfinite(r["test_mae_ms"])


def test_correr_agrega_metricas_del_hibrido(tmp_path):
    from asistente.experimento import correr

    cfg = cfg_chica(**{"simulacion.modo": "desde_partitura", "modelo.ancla_dev": "partitura"})
    f = correr(cfg, "prueba", "v", registro="", resultados=str(tmp_path))
    # en 8 s puede no haber notas desviadas >= 50 ms (mae_desv_ms = nan a propósito): se usa la MAE total
    assert np.isfinite(f["valid_hibrido_mae_ms"]) and "valid_hibrido_f1_avisos" in f


def test_hibrido_con_red_de_ancla_tocada(tmp_path):
    from asistente.experimento import correr

    cfg = cfg_chica(**{"simulacion.modo": "desde_partitura", "modelo.ancla_dev": "tocado"})
    f = correr(cfg, "prueba", "v", registro="", resultados=str(tmp_path))
    assert np.isfinite(f["valid_hibrido_mae_ms"]) and 0 <= f["valid_hibrido_f1_avisos"] <= 1
    assert 0 <= f["valid_red_nota_f1_avisos"] <= 1 and np.isfinite(f["valid_red_nota_mae_ms"])


def test_valid_con_otra_ancla_tiene_las_mismas_entradas():
    cfg_t = cfg_chica(**{"simulacion.modo": "desde_partitura"})
    cfg_p = cfg_chica(**{"simulacion.modo": "desde_partitura", "modelo.ancla_dev": "partitura"})
    g = armar_grabaciones(cfg_t)["valid"]
    (Xt, et, _, mt), (Xp, ep, _, mp) = Ventanas(g, cfg_t, False, 5).datos[0], Ventanas(g, cfg_p, False, 5).datos[0]
    assert np.array_equal(Xt, Xp) and np.array_equal(et, ep)  # mismas entradas y mismos estados
    assert abs(mt.sum() - mp.sum()) <= 2  # mismas notas emparejadas (salvo choques en la rejilla)


def test_correr_agrega_columnas_por_nota(tmp_path):
    from asistente.experimento import correr

    cfg = cfg_chica(**{"simulacion.modo": "desde_partitura", "modelo.ancla_dev": "partitura"})
    f = correr(cfg, "prueba", "v", registro="", resultados=str(tmp_path))
    assert 0 <= f["valid_hibrido_nota_f1_avisos"] <= 1 and "valid_hibrido_prec_avisos" in f
    # con ancla en la partitura, la red sola se mide con sus propios ms, sin reubicarlos
    assert 0 <= f["valid_red_nota_f1_avisos"] <= 1 and "valid_red_nota_f1_aviso_tarde" in f
    cfg_r = cfg_chica(**{"simulacion.modo": "desde_partitura", "modelo.ancla_dev": "partitura", "modelo.tipo": "regla"})
    f = correr(cfg_r, "prueba", "r", registro="", resultados=str(tmp_path))
    assert 0 <= f["valid_nota_f1_avisos"] <= 1


def test_barrido_salta_corridas_hechas(tmp_path):
    import yaml

    from asistente.experimento import correr_barrido

    (tmp_path / "base.yaml").write_text(
        yaml.safe_dump({"datos": {"n_train": 2, "n_valid": 1, "n_test": 1, "dur_s": 8}, "entrenamiento": {"epocas": 1}})
    )
    (tmp_path / "b.yaml").write_text(
        yaml.safe_dump(
            {"experimento": "P", "base": "base.yaml", "semillas": [1], "variantes": {"regla": {"modelo.tipo": "regla"}}}
        )
    )
    reg = str(tmp_path / "r.csv")
    assert len(correr_barrido(str(tmp_path / "b.yaml"), reg, str(tmp_path / "res"))) == 1
    assert len(correr_barrido(str(tmp_path / "b.yaml"), reg, str(tmp_path / "res"), saltar_hechas=True)) == 0
    f = correr_barrido(str(tmp_path / "b.yaml"), reg, str(tmp_path / "res"), cambios_extra={"datos.dur_s": 9})
    assert len(f) == 1 and "torch" in f[0]


def test_barrido_guarda_los_pesos(tmp_path):
    import yaml

    from asistente.experimento import correr_barrido

    (tmp_path / "base.yaml").write_text(
        yaml.safe_dump({"datos": {"n_train": 2, "n_valid": 1, "n_test": 1, "dur_s": 8}, "entrenamiento": {"epocas": 1}})
    )
    (tmp_path / "b.yaml").write_text(
        yaml.safe_dump(
            {"experimento": "P", "base": "base.yaml", "semillas": [1], "variantes": {"red": {"modelo.oculto": 8}}}
        )
    )
    f = correr_barrido(str(tmp_path / "b.yaml"), "", str(tmp_path / "res"), guardar_modelo=True)
    pesos = list((tmp_path / "res" / "P" / "red" / "s1").glob("modelo_*.pt"))
    assert len(pesos) == 1 and f[0]["parametros"] > 0
    m = AsistenteRitmo(C.Modelo(oculto=8))
    m.load_state_dict(torch.load(pesos[0]))  # se puede volver a cargar


# ------------------------------------------------------------------ E21: estrategias para los ms y los avisos
def test_combinar_ms():
    from asistente.entrenamiento import combinar_ms

    red = np.array([[1.2, 0.8, -0.9, 0.3]], np.float32)  # 120, 80, -90 y 30 ms
    regla = np.array([[0.9, -0.6, 0.0, 1.0]], np.float32)
    # la regla confirma la 1.ª y la 4.ª (mismo lado, >= 50 ms); en la 4.ª quedan los 30 ms de la red (sin aviso)
    assert np.allclose(combinar_ms(red, regla, "confirmada", 50), [[1.2, 0, 0, 0.3]])
    assert np.allclose(combinar_ms(red, regla, "promedio"), (red + regla) / 2)
    assert np.allclose(combinar_ms(red, regla, "umbral", 50, umbral_ms=85), [[1.2, 0, -0.9, 0]])
    assert combinar_ms(red, regla, "red") is red and combinar_ms(red, regla, "regla") is regla
    with pytest.raises(ValueError):
        combinar_ms(red, regla, "otra")


def test_reevaluar_repite_lo_anotado_al_entrenar(tmp_path):
    import yaml

    from asistente import reevaluar
    from asistente.experimento import correr_barrido
    from asistente.registro import leer

    base = {
        "datos": {"n_train": 2, "n_valid": 1, "n_test": 1, "dur_s": 8},
        "simulacion": {"modo": "desde_partitura"},
        "modelo": {"oculto": 8, "ancla_dev": "partitura"},
        "entrenamiento": {"epocas": 2},
    }
    (tmp_path / "base.yaml").write_text(yaml.safe_dump(base))
    (tmp_path / "b.yaml").write_text(
        yaml.safe_dump({"experimento": "P", "base": "base.yaml", "semillas": [1], "variantes": {"red": {}}})
    )
    f = correr_barrido(str(tmp_path / "b.yaml"), "", str(tmp_path / "res"), guardar_modelo=True)[0]
    estr = {"regla": {"modo": "regla"}, "red": {"modo": "red"}, "confirmada": {"modo": "confirmada"}}
    (tmp_path / "e.yaml").write_text(yaml.safe_dump({"experimento": "R", "modelos": ["P/red"], "estrategias": estr}))
    reg = tmp_path / "r.csv"
    reevaluar.main([str(tmp_path / "e.yaml"), "--resultados", str(tmp_path / "res"), "--registro", str(reg)])
    (r,) = leer(str(reg))
    # mismo valid y misma red: "regla" es el híbrido y "red" la red sola de E19-E20
    assert float(r["valid_regla_f1_avisos"]) == pytest.approx(f["valid_hibrido_nota_f1_avisos"])
    assert float(r["valid_red_f1_avisos"]) == pytest.approx(f["valid_red_nota_f1_avisos"])
    assert float(r["valid_f1_macro"]) == pytest.approx(f["valid_f1_macro"])
    assert r["variante"] == "red" and r["origen"] == "P/red" and 0 <= float(r["valid_confirmada_f1_avisos"]) <= 1
    assert r["dispositivo"] and "torch" in r
    assert 0 <= float(r["valid_confirmada_f1_aviso_omitida"]) <= 1 and "valid_red_f1_aviso_agregada" in r


def test_reevaluar_en_test_repite_el_test_del_entrenamiento(tmp_path):
    """E25: el test que reconstruye la reevaluación es el mismo que mide el entrenamiento con usar_test."""
    import yaml

    from asistente import reevaluar
    from asistente.experimento import correr_barrido
    from asistente.registro import leer

    base = {
        "datos": {"n_train": 2, "n_valid": 1, "n_test": 2, "dur_s": 8},
        "simulacion": {"modo": "desde_partitura"},
        "modelo": {"oculto": 8, "ancla_dev": "partitura"},
        "entrenamiento": {"epocas": 1},
        "evaluacion": {"usar_test": True},
    }
    (tmp_path / "base.yaml").write_text(yaml.safe_dump(base))
    (tmp_path / "b.yaml").write_text(
        yaml.safe_dump({"experimento": "P", "base": "base.yaml", "semillas": [1], "variantes": {"red": {}}})
    )
    f = correr_barrido(str(tmp_path / "b.yaml"), "", str(tmp_path / "res"), guardar_modelo=True)[0]
    e = {
        "experimento": "T",
        "split": "test",
        "modelos": [{"carpeta": "P/red", "cambios": {"datos.n_valid": 3}}],  # cambiar valid no toca el test
        "estrategias": {"regla": {"estado": "regla"}, "final": {"modo": "promedio", "agregadas": "emparejado"}},
    }
    (tmp_path / "e.yaml").write_text(yaml.safe_dump(e))
    reg = tmp_path / "r.csv"
    reevaluar.main([str(tmp_path / "e.yaml"), "--resultados", str(tmp_path / "res"), "--registro", str(reg)])
    (r,) = leer(str(reg))
    assert float(r["test_f1_macro"]) == pytest.approx(f["test_f1_macro"]) and int(r["test_n_grabaciones"]) == 2
    assert 0 <= float(r["test_final_f1_avisos"]) <= 1 and 0 <= float(r["test_regla_f1_macro"]) <= 1
    assert "valid_f1_macro" not in r


# ------------------------------------------------------------------ detectores reales (V2N)
def test_detector_video_ensambla_el_centro_de_cada_ventana():
    """key_hold de DetectorVideo, con un modelo falso que devuelve el número de ventana: ventanas de 25
    cuadros cada 13, y de cada una se conserva el centro (como stitch_center de V2N)."""
    from asistente.pianovam import DetectorVideo

    class Falso(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.n = 0

        def forward(self, pixel_values):
            B = pixel_values.shape[0]
            out = torch.arange(self.n, self.n + B, dtype=torch.float32)[:, None, None].expand(B, 25, 88)
            self.n += B
            return {"frame_probs": out}

    det = DetectorVideo.__new__(DetectorVideo)  # sin cargar V2N
    det.modelo, det.device, det.ventana, det.paso, det.lote = Falso(), "cpu", 25, 13, 2
    kh = det.key_hold(np.zeros((75, 144, 800), np.uint8))  # ventanas en 0, 13, 26, 39 y 50
    assert kh.shape == (75, 88)
    # cortes en los puntos medios entre ventanas vecinas: (13+25)//2=19, (26+38)//2=32, 45, (50+64)//2=57
    assert kh[:19, 0].tolist() == [0] * 19 and kh[19:32, 0].tolist() == [1] * 13 and kh[57:, 0].tolist() == [4] * 18
    corto = det.key_hold(np.zeros((10, 144, 800), np.uint8))  # menos de 1 s: se rellena y se recorta
    assert corto.shape == (10, 88)


def test_desfase_av():
    from asistente.pianovam import desfase_av

    V = np.zeros((100, 88), np.float32)
    A = np.zeros((100, 88), np.float32)
    for i in (10, 30, 55, 80):
        V[i : i + 5, 3] = 1  # el video ve la tecla bajar en i
        A[i + 2, 3] = 1  # el audio la oye 2 pasos (80 ms) después
    assert desfase_av(V, A) == 2
    assert desfase_av(V, np.zeros_like(A)) == 0  # sin audio: sin desfase que medir


def test_afinar_parte_de_los_pesos_guardados(tmp_path):
    """E27: con entrenamiento.inicializar la red arranca con los pesos de otra corrida (afinar)."""
    import glob

    import yaml

    from asistente.experimento import correr_barrido

    base = {"datos": {"n_train": 2, "n_valid": 1, "n_test": 1, "dur_s": 8}, "modelo": {"oculto": 8}}
    (tmp_path / "base.yaml").write_text(yaml.safe_dump({**base, "entrenamiento": {"epocas": 1}}))
    (tmp_path / "a.yaml").write_text(
        yaml.safe_dump({"experimento": "A", "base": "base.yaml", "semillas": [3], "variantes": {"red": {}}})
    )
    correr_barrido(str(tmp_path / "a.yaml"), "", str(tmp_path / "res"), guardar_modelo=True)
    origen = torch.load(glob.glob(str(tmp_path / "res/A/red/s3/modelo_*.pt"))[0])
    # afinar con 0 épocas de mejora posible no existe; se comprueba la carga con lr = 0 (los pesos no cambian)
    cambios = {"entrenamiento.inicializar": "A/red/s{semilla}", "entrenamiento.lr": 0.0, "entrenamiento.epocas": 1}
    (tmp_path / "b.yaml").write_text(
        yaml.safe_dump({"experimento": "B", "base": "base.yaml", "semillas": [3], "variantes": {"afinado": cambios}})
    )
    f = correr_barrido(str(tmp_path / "b.yaml"), "", str(tmp_path / "res"), guardar_modelo=True)[0]
    afinado = torch.load(glob.glob(str(tmp_path / "res/B/afinado/s3/modelo_*.pt"))[0])
    assert f["inicializado_desde"] == "A/red/s3"
    assert all(torch.allclose(origen[k], afinado[k]) for k in origen)
    from asistente import config as C

    sin = C.desde_dict(yaml.safe_load((tmp_path / "base.yaml").read_text()))
    con = C.desde_dict(C.aplicar_cambios(sin.a_dict(), {"entrenamiento.inicializar": "x"}))
    assert sin.huella() != con.huella() and "inicializar" not in str(sin.huella())
