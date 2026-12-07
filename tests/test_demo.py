"""Demo con grabación propia: alinear relojes y sacar los errores reales del MIDI del teclado (sin detectores)."""

import numpy as np
import pytest

from asistente.constantes import AGREGADA, CORRECTA, OMITIDA
from asistente.demo import correr_notas, eventos_reales, mejor_corrimiento, partitura_en_segundos, posicion_tecla
from asistente.partitura import notas_a_roll, simular_interpretacion


def _partitura():
    # Do4 Re4 Mi4 Fa4 en negras a 60 BPM, y un acorde Do3+Sol3 al inicio
    n = [(60, 0.0, 1.0), (62, 1.0, 2.0), (64, 2.0, 3.0), (65, 3.0, 4.0), (48, 0.0, 2.0), (55, 0.0, 2.0)]
    return np.array(n, dtype=np.float64)


def test_eventos_reales_clasifica_cada_nota():
    toc = np.array(
        [
            (60, 0.02, 0.9),  # correcta, 20 ms tarde
            (62, 0.85, 1.9),  # correcta, 150 ms antes
            # Mi4 no se toca
            (65, 3.0, 4.0),  # correcta
            (48, 0.0, 2.0),
            (55, 0.0, 2.0),
            (67, 2.0, 2.5),  # de más (no está en la partitura)
            (65, 3.6, 3.9),  # Fa4 repetido: de más (la escrita ya tiene pareja)
        ]
    )
    ev = eventos_reales(_partitura(), toc)
    tipos = {(int(t), int(p), round(on, 2)): d for t, p, on, d, _ in ev}
    assert tipos[(CORRECTA, 60, 0.02)] == 20.0
    assert round(tipos[(CORRECTA, 62, 0.85)]) == -150
    assert (OMITIDA, 64, 2.0) in tipos
    assert (AGREGADA, 67, 2.0) in tipos and (AGREGADA, 65, 3.6) in tipos
    assert sum(int(e[0]) == CORRECTA for e in ev) == 5


def test_eventos_reales_muy_lejos_es_no_tocada_y_de_mas():
    toc = np.array([(60, 0.5, 1.0)])  # 500 ms tarde, más que radio_ms
    ev = eventos_reales(np.array([(60, 0.0, 1.0)]), toc, radio_ms=350)
    assert sorted(int(e[0]) for e in ev) == [OMITIDA, AGREGADA]


def test_eventos_reales_recupera_la_simulacion():
    """Con errores simulados (desviaciones de hasta 300 ms), el emparejamiento encuentra casi los mismos eventos."""
    rng = np.random.default_rng(0)
    part = _escala_larga()
    toc, ev_sim = simular_interpretacion(part, rng, jitter_ms=10.0)
    ev = eventos_reales(part, toc)
    for tipo in (CORRECTA, OMITIDA, AGREGADA):
        n_sim, n = (ev_sim[:, 0] == tipo).sum(), (ev[:, 0] == tipo).sum()
        assert abs(int(n_sim) - int(n)) <= max(1, 0.05 * n_sim)


def _escala_larga():
    alturas = np.random.default_rng(1).integers(55, 80, 96)  # sin repetirse cada pocos compases
    return np.array([(p, i * 0.5, i * 0.5 + 0.45) for i, p in enumerate(alturas)], dtype=np.float64)


def test_mejor_corrimiento_encuentra_el_desfase():
    part = _escala_larga()
    T = 200
    _, on = notas_a_roll(part, T, 0.04)
    senal = np.zeros((T + 300, 88), np.float32)
    _, on2 = notas_a_roll(correr_notas(part, 3.2), T + 300, 0.04)  # el mismo contenido, 3.2 s después
    senal += on2 * 0.9
    assert mejor_corrimiento(on, senal, 0, T + 299) == 80
    assert mejor_corrimiento(on2, on, -400, 400) == -80


def test_partitura_en_segundos_minueto(tmp_path):
    pretty_midi = pytest.importorskip("pretty_midi")

    pm = pretty_midi.PrettyMIDI(initial_tempo=120)
    pm.time_signature_changes.append(pretty_midi.TimeSignature(3, 4, 0))
    inst = pretty_midi.Instrument(0)
    inst.notes += [pretty_midi.Note(80, 74, 0.0, 0.5), pretty_midi.Note(80, 67, 0.5, 0.75)]  # negra y corchea
    pm.instruments.append(inst)
    pm.write(str(tmp_path / "p.mid"))
    p = partitura_en_segundos(tmp_path / "p.mid", 60)  # a 60 negras por minuto: negra = 1 s
    assert p["compas"] == 3 and p["compas_txt"] == "3/4" and p["bpm"] == 60
    np.testing.assert_allclose(p["notas"], [[74, 0.0, 1.0], [67, 1.0, 1.5]], atol=1e-6)


def test_posicion_tecla():
    assert posicion_tecla(0) == 0.5 / 52 and posicion_tecla(87) == 51.5 / 52
    assert posicion_tecla(39 + 1) > posicion_tecla(39) and posicion_tecla(1) == 1 / 52  # Do4 < Do#4; La#0


def test_en_vivo_entrega_lo_mismo_que_el_reporte_final():
    """Ventana por ventana, con la regla: los avisos que se entregan en vivo son los del reporte completo, que a su
    vez es el reporte fuera de línea con las mismas entradas."""
    from asistente.demo import EnVivo, entradas_desde_midi
    from asistente.reporte import reporte_hibrido

    part = _escala_larga()
    toc, _ = simular_interpretacion(part, np.random.default_rng(2), 0.08, 0.08, 0.15, (60, 300), 20.0)
    v = EnVivo(part, bpm=120.0, compas=4, predecir_ventana=None, min_pasos=3)
    entregados, retrasos = [], []
    for t in np.arange(-1.0, v.T * v.paso, 0.1):
        vis = toc[toc[:, 1] <= t].copy()
        vis[:, 2] = np.minimum(vis[:, 2], max(t, 0.0))
        for a in v.actualizar(vis, t):
            entregados.append(a)
            retrasos.append(t - a.t_s)
    entregados += v.terminar(toc)
    final = v.reporte_completo()
    clave = lambda lista: sorted((a.tipo, a.tecla, a.paso) for a in lista)  # noqa: E731
    assert clave(entregados) == clave(final) and len(final) > 10
    assert max(retrasos) < 3.0  # ventana de 2 s + 1 s de salto
    V, A = entradas_desde_midi(toc, v.T)
    X = np.concatenate([V, A, v.S], axis=1)
    from asistente.linea_base import predecir_regla

    fuera = reporte_hibrido(predecir_regla(X, ancla="partitura")[0], X, 120.0, 4, min_pasos=3, ms="regla")
    assert clave(fuera) == clave(final)
