"""MAESTRO (MIDI) como fuente de interpretaciones reales, sin red: CSV y MIDI pequeños generados en la prueba."""

import csv

import numpy as np
import pytest

pretty_midi = pytest.importorskip("pretty_midi")

from asistente import config as C  # noqa: E402
from asistente.datos import Ventanas, armar_grabaciones  # noqa: E402


@pytest.fixture
def carpeta(tmp_path):
    filas = []
    for i, split in enumerate(["train"] * 4 + ["validation"] * 2 + ["test"] * 2):
        pm = pretty_midi.PrettyMIDI()
        inst = pretty_midi.Instrument(0)
        for k in range(60):
            t = k * 0.25 + 0.01 * i
            inst.notes.append(pretty_midi.Note(80, 60 + (k % 7), t, t + 0.2))
        pm.instruments.append(inst)
        nombre = f"2018/obra{i}.midi"
        (tmp_path / "2018").mkdir(exist_ok=True)
        pm.write(str(tmp_path / nombre))
        filas.append(
            dict(
                canonical_composer="X",
                canonical_title=f"Obra {i}",
                split=split,
                year="2018",
                midi_filename=nombre,
                audio_filename="",
                duration="15",
            )
        )
    with open(tmp_path / "maestro-v3.0.0.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(filas[0]))
        w.writeheader()
        w.writerows(filas)
    return tmp_path


def test_maestro_midi_respeta_splits_y_entrena(carpeta):
    cfg = C.desde_dict(
        {
            "datos": {"fuente": "maestro_midi", "dir_maestro": str(carpeta), "n_train": 3, "n_valid": 2, "n_test": 1},
            "simulacion": {"modo": "desde_tocado"},
        }
    )
    sp = armar_grabaciones(cfg)
    assert [len(sp[s]) for s in ("train", "valid", "test")] == [3, 2, 1]
    ids = {s: {g["id"] for g in sp[s]} for s in sp}
    assert not (ids["train"] & ids["valid"]) and all(g["perfil"] == "maestro" for g in sp["train"])
    X, est, _, _ = Ventanas(sp["valid"], cfg, False, 1).datos[0]
    assert X.shape[1] == 264 and (est > 0).any()
    assert np.array_equal(armar_grabaciones(cfg)["train"][0]["V"], sp["train"][0]["V"])  # reproducible


def test_maestro_no_admite_modo_metronomo(carpeta):
    cfg = C.desde_dict(
        {"datos": {"fuente": "maestro_midi", "dir_maestro": str(carpeta)}, "simulacion": {"modo": "desde_partitura"}}
    )
    with pytest.raises(ValueError):
        armar_grabaciones(cfg)
