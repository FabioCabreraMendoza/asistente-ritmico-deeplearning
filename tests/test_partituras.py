"""Partituras reales (Mutopia) como ejercicios: sin red, con MIDI pequeños generados en la prueba."""

import csv

import numpy as np
import pytest

pretty_midi = pytest.importorskip("pretty_midi")

from asistente import config as C  # noqa: E402
from asistente.datos import Ventanas, armar_grabaciones  # noqa: E402
from asistente.partituras import leer_partitura_midi, separar_obras, tramos  # noqa: E402


def midi_de_prueba(ruta, num=4, den=4, compases=40, bpm=120):
    pm = pretty_midi.PrettyMIDI(initial_tempo=bpm)
    pm.time_signature_changes.append(pretty_midi.TimeSignature(num, den, 0))
    inst = pretty_midi.Instrument(0)
    negra = 60.0 / bpm
    por_compas = num * 4 / den
    for c in range(compases):
        for b in range(int(por_compas)):
            t = (c * por_compas + b) * negra
            inst.notes.append(pretty_midi.Note(80, 60 + (b % 5), t, t + 0.9 * negra))
    pm.instruments.append(inst)
    pm.write(str(ruta))


@pytest.fixture
def carpeta(tmp_path):
    filas = []
    for i, (num, den) in enumerate([(4, 4), (3, 4), (6, 8), (2, 4)] * 3):
        ruta = tmp_path / f"obra{i}.mid"
        midi_de_prueba(ruta, num, den)
        filas.append(
            dict(
                id=f"C{i % 3}/obra{i}",
                coleccion=f"C{i % 3}",
                titulo="t",
                compositor="x",
                licencia="Public Domain",
                archivo=ruta.name,
            )
        )
    with open(tmp_path / "manifiesto.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(filas[0]))
        w.writeheader()
        w.writerows(filas)
    return tmp_path


def test_leer_y_cortar_en_barras(carpeta):
    p = leer_partitura_midi(carpeta / "obra2.mid")  # 6/8
    assert (p["numerador"], p["denominador"]) == (6, 8) and np.allclose(p["notas"][0, 1:], [0, 0.9])
    ts = tramos(p, bpm_negra=60, dur_s=30, minimo_s=5)
    compas_s = 3.0  # 6/8 = 3 negras = 3 s a 60
    assert len(ts) > 1 and all(t[:, 1].min() == 0 for t in ts)
    assert all(abs(t[:, 2].max() / compas_s - round(t[:, 2].max() / compas_s)) < 0.4 for t in ts)


def test_separacion_por_obra(carpeta):
    from asistente.partituras import leer_manifiesto

    s = separar_obras(leer_manifiesto(carpeta), semilla=0)
    ids = {k: {f["id"] for f in v} for k, v in s.items()}
    assert not (ids["train"] & ids["valid"]) and not (ids["train"] & ids["test"]) and len(ids["valid"]) > 0


def test_fuentes_partituras_y_mixta(carpeta):
    base = {
        "datos": {"dir_partituras": str(carpeta), "n_train": 4, "n_valid": 2, "n_test": 2, "dur_s": 20},
        "simulacion": {"modo": "desde_partitura"},
    }
    cfg = C.desde_dict(C.aplicar_cambios(base, {"datos.fuente": "partituras"}))
    sp = armar_grabaciones(cfg)
    assert all("obra" in g for g in sp["valid"]) and sp["valid"][0]["compas_txt"] in ("4/4", "3/4", "6/8", "2/4")
    X, est, _, _ = Ventanas(sp["valid"], cfg, False, 1).datos[0]
    assert X.shape[1] == 264 and (est > 0).any()
    cfg_m = C.desde_dict(C.aplicar_cambios(base, {"datos.fuente": "mixta", "datos.fuente_eval": "partituras"}))
    sp_m = armar_grabaciones(cfg_m)
    assert sum("obra" in g for g in sp_m["train"]) == 2 and all("obra" in g for g in sp_m["valid"])
    # las sintéticas de la mezcla son las mismas que genera la fuente sintética sola
    cfg_s = C.desde_dict(C.aplicar_cambios(base, {"datos.fuente": "sintetica"}))
    s = armar_grabaciones(cfg_s)["train"][0]
    assert np.array_equal(s["partitura"], sp_m["train"][0]["partitura"])


def test_unidad_del_compas_en_6_8(carpeta):
    base = {
        "datos": {
            "dir_partituras": str(carpeta),
            "fuente": "partituras",
            "n_train": 50,
            "n_valid": 50,
            "n_test": 50,
            "dur_s": 20,
        },
        "simulacion": {"modo": "desde_partitura"},
    }
    sp = armar_grabaciones(C.desde_dict(base))
    g = next(g for s in sp.values() for g in s if g["compas_txt"] == "6/8")
    assert g["compas"] == 6 and 100 <= g["bpm"] <= 200  # corcheas por minuto (negra 50-100 del perfil adulto)


def test_partituras_exigen_modo_metronomo(carpeta):
    cfg = C.desde_dict({"datos": {"dir_partituras": str(carpeta), "fuente": "partituras"}})
    with pytest.raises(ValueError):
        armar_grabaciones(cfg)
