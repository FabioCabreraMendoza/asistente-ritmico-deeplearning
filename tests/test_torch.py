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
