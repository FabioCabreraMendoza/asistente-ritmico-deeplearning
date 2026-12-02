"""PianoVAM sin red: formato de metadata.json verificado el 29/11/2026 (esquinas como texto "x, y")."""

import numpy as np
import pytest

from asistente.pianovam import _recortar, resumen_metadata, split_y_esquinas

META = {
    "0": {
        "record_time": "2024-02-14_19-10-09",
        "split": "train",
        "P1_skill": "Advanced",
        "P1_age": "20-29",
        "performance_method": "Solo",
        "Point_LT": "121, 355",
        "Point_RT": "1839, 345",
        "Point_RB": "1839, 558",
        "Point_LB": "120, 564",
    },
    "1": {
        "record_time": "2024-02-15_10-00-00",
        "split": "valid",
        "P1_skill": "Beginner",
        "P1_age": "30-39",
        "performance_method": "Solo",
        "Point_LT": None,
        "Point_RT": "1, 1",
        "Point_RB": "1, 1",
        "Point_LB": "1, 1",
    },
}


def test_split_y_esquinas_convierte_texto():
    split, esq = split_y_esquinas(META, "2024-02-14_19-10-09")
    assert split == "train"
    assert esq == [[121.0, 355.0], [1839.0, 345.0], [1839.0, 558.0], [120.0, 564.0]]
    assert np.float32(esq).shape == (4, 2)  # lo que recibe cv2.getPerspectiveTransform


def test_esquinas_faltantes_y_grabacion_desconocida():
    assert split_y_esquinas(META, "2024-02-15_10-00-00") == ("valid", None)
    assert split_y_esquinas(META, "no-existe") == (None, None)


def test_resumen_sin_nombres():
    r = resumen_metadata(META)
    assert r["split"] == {"train": 1, "valid": 1} and r["P1_skill"] == {"Advanced": 1, "Beginner": 1}


def test_recortar():
    n = np.array([(60, 1.0, 2.0), (62, 9.5, 11.0), (64, 12.0, 13.0)], float)
    r = _recortar(n, 10.0)
    assert len(r) == 2 and r[1, 2] == 10.0
    assert len(_recortar(n, 0)) == 3


def test_midi_dañado_se_descarga_de_nuevo(tmp_path):
    """Colab (caché en Drive): el MIDI llegó dañado ("MThd not found"). Se reintenta con force_download."""
    pretty_midi = pytest.importorskip("pretty_midi")
    from asistente.pianovam import notas_midi_hf

    bueno, malo = tmp_path / "bueno.mid", tmp_path / "malo.mid"
    pm = pretty_midi.PrettyMIDI()
    inst = pretty_midi.Instrument(0)
    inst.notes.append(pretty_midi.Note(velocity=80, pitch=60, start=0.5, end=1.0))
    pm.instruments.append(inst)
    pm.write(str(bueno))
    malo.write_bytes(b"\x00" * 64)
    llamadas = []

    def descargar(repo, ruta, repo_type, force_download=False):
        llamadas.append(force_download)
        return str(bueno if force_download else malo)

    notas = notas_midi_hf("MIDI/x.mid", descargar)
    assert llamadas == [False, True] and notas.shape == (1, 3) and notas[0, 0] == 60

    with pytest.raises(RuntimeError, match="MIDI/x.mid"):
        notas_midi_hf("MIDI/x.mid", lambda *a, **k: str(malo))
