"""Demo en vivo: el estudiante toca con el metrónomo del asistente y los avisos aparecen con 2 a 3 s de retraso.

Simplificación (declararla en la defensa): las entradas de video y audio salen del MIDI del teclado por USB, no de
V2N y la CRNN. Con entradas así de limpias, la regla con el posprocesado de E22-E24 (por defecto) da mejores avisos
que la red de `configs/demo_midi.yaml` (valid: 0.802 contra 0.770, docs/EXPERIMENTOS.md); --modelo muestra la red.
La red es bidireccional: mira 2 s completos antes de decidir, por eso el retraso (la regla usa el mismo esquema).

En la computadora con el teclado conectado por USB (Windows, Mac o Linux):
  pip install -e . pretty_midi mido python-rtmidi sounddevice opencv-python      (Python 3.10 a 3.12)
  (no hace falta requirements.txt ni GPU; para --modelo, además: pip install torch)
  python scripts/demo_vivo.py --listar                     # puertos MIDI disponibles
  python scripts/demo_vivo.py --partitura <minueto.mid> --bpm 72      # [--modelo <carpeta de la red demo_midi>]

Sin teclado (para probar): --simular toma.mid reproduce un MIDI grabado como si se tocara en vivo (su 0 s = el
compás 1); --rapido 10 lo acelera; --sin-ventana escribe los avisos en la terminal; --sin-clic sin metrónomo.
Al terminar deja en --salida lo tocado (tocado.mid) y el reporte completo (reporte.md).
"""

from __future__ import annotations

import argparse
import threading
import time
from pathlib import Path

import numpy as np

COLORES = {"omitida": (40, 39, 214), "agregada": (14, 127, 255), "tarde": (180, 119, 31), "temprano": (189, 103, 148)}
TEXTO = {"omitida": "no se toco", "agregada": "de mas", "tarde": "tarde", "temprano": "antes"}


class Reloj:
    """Segundos desde el compás 1 (negativos durante la cuenta). `rapido` acelera el tiempo (solo para simular)."""

    def __init__(self, cuenta_s: float, rapido: float = 1.0):
        self.t0, self.cuenta, self.rapido = time.perf_counter(), cuenta_s, rapido

    def ahora(self) -> float:
        return (time.perf_counter() - self.t0) * self.rapido - self.cuenta


class Tocado:
    """Notas tocadas (altura, inicio, fin) en el reloj del compás 1; las que siguen sonando quedan abiertas."""

    def __init__(self):
        self.cerradas, self.abiertas, self.lock = [], {}, threading.Lock()

    def evento(self, nota: int, prendida: bool, t: float):
        with self.lock:
            if prendida:
                if nota in self.abiertas:  # se volvió a tocar sin soltar: se cierra la anterior
                    self.cerradas.append((nota, self.abiertas.pop(nota), t))
                self.abiertas[nota] = t
            elif nota in self.abiertas:
                self.cerradas.append((nota, self.abiertas.pop(nota), t))

    def notas(self, t: float) -> np.ndarray:
        with self.lock:
            todas = self.cerradas + [(n, on, max(t, on + 0.04)) for n, on in self.abiertas.items()]
        return np.array(sorted(todas, key=lambda x: x[1]), dtype=np.float64).reshape(-1, 3)


def escuchar_puerto(nombre, tocado: Tocado, reloj: Reloj):
    import mido

    def recibir(msg):
        if msg.type in ("note_on", "note_off"):
            tocado.evento(msg.note, msg.type == "note_on" and msg.velocity > 0, reloj.ahora())

    nombres = mido.get_input_names()
    if not nombres:
        raise SystemExit("No hay puertos MIDI. ¿Está el teclado conectado por USB y encendido?")
    elegido = nombre or nombres[0]
    print(f"escuchando el puerto MIDI: {elegido}")
    return mido.open_input(elegido, callback=recibir)


def simular_puerto(ruta, tocado: Tocado, reloj: Reloj):
    """Reproduce un MIDI grabado como si llegara del teclado (su 0 s = el compás 1)."""
    from asistente.demo import notas_midi

    eventos = sorted([(on, n, True) for n, on, _ in notas_midi(ruta)] + [(off, n, False) for n, _, off in
                     notas_midi(ruta)])  # fmt: skip

    def correr():
        for t, n, prendida in eventos:
            while reloj.ahora() < t:
                time.sleep(0.002)
            tocado.evento(int(n), prendida, t)

    threading.Thread(target=correr, daemon=True).start()


def metronomo(reloj: Reloj, bpm: float, pulsos: int, fin_s: float, adelanto_s: float = 0.0):
    """Clic en cada negra (más agudo en el primer tiempo), desde la cuenta hasta el final. `adelanto_s`: se lanza
    antes para compensar el retraso de la salida de audio (en Windows puede ser de 50 a 150 ms)."""
    import sounddevice as sd

    sd.default.latency = "low"

    sr = 44100
    t = np.arange(int(0.03 * sr)) / sr
    clic = {f: (0.4 * np.sin(2 * np.pi * f * t) * np.exp(-t * 120)).astype(np.float32) for f in (1500, 1000)}
    s_pulso = 60.0 / bpm

    def correr():
        k = int(np.floor(reloj.ahora() / s_pulso)) + 1
        while k * s_pulso < fin_s:
            while reloj.ahora() < k * s_pulso - adelanto_s:
                time.sleep(0.001)
            sd.play(clic[1500 if k % pulsos == 0 else 1000], sr)
            k += 1

    threading.Thread(target=correr, daemon=True).start()


def dibujar(part, tocadas, avisos, t, bpm_negra, pulsos, s_compas, ultimos, final=False):
    """Ventana: partitura que avanza (gris), lo tocado (oscuro) y los avisos (círculos de color)."""
    import cv2

    from asistente.reporte import nombre_nota

    ancho, alto, x_ahora, pps = 1280, 560, 900, 110  # píxeles por segundo
    img = np.full((alto, ancho, 3), 250, np.uint8)
    lo, hi = int(part[:, 0].min()) - 2, int(part[:, 0].max()) + 2
    arriba, abajo = 70, 400
    y = lambda p: int(abajo - (p - lo) / (hi - lo) * (abajo - arriba))  # noqa: E731
    x = lambda s: int(x_ahora + (s - t) * pps)  # noqa: E731
    for c in range(int(t / s_compas) - 10, int(t / s_compas) + 6):
        if c >= 0:
            cv2.line(img, (x(c * s_compas), arriba - 10), (x(c * s_compas), abajo + 5), (220, 220, 220), 1)
            cv2.putText(img, str(c + 1), (x(c * s_compas) + 3, arriba - 15), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                        (150, 150, 150), 1)  # fmt: skip
    for p in range(lo, hi + 1):
        if p % 12 == 0:
            cv2.putText(img, nombre_nota(p - 21), (5, y(p) + 5), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (120, 120, 120), 1)
    h = max(3, (abajo - arriba) // (hi - lo) - 1)
    for p, on, off in part:
        cv2.rectangle(img, (x(on), y(p) - h // 2), (x(off), y(p) + h // 2), (205, 205, 205), -1)
    for p, on, off in tocadas:
        cv2.rectangle(img, (x(on), y(p) - 2), (max(x(off), x(on) + 2), y(p) + 2), (60, 60, 60), -1)
    for a in avisos:
        cv2.circle(img, (x(a.t_s), y(a.tecla + 21)), 11, COLORES[a.tipo], 3)
    cv2.line(img, (x_ahora, arriba - 10), (x_ahora, abajo + 5), (0, 0, 200), 2)
    compas = int(t // s_compas) + 1 if t >= 0 else 0
    pulso = int((t % s_compas) // (60.0 / bpm_negra)) + 1 if t >= 0 else int(-t // (60.0 / bpm_negra)) + 1
    cab = "Fin. Reporte completo en la terminal" if final else (f"Compas {compas}, tiempo {pulso}" if t >= 0
                                                                 else f"Cuenta: {pulso}")  # fmt: skip
    cv2.putText(img, cab, (10, 35), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (30, 30, 30), 2)
    cv2.putText(img, "gris: partitura   oscuro: lo tocado   circulos: avisos (llegan 2-3 s despues)", (420, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (100, 100, 100), 1)  # fmt: skip
    for i, a in enumerate(ultimos[-5:]):
        que = TEXTO[a.tipo] + (f" {abs(a.ms):.0f} ms" if a.ms is not None else "")
        linea = f"compas {a.compas}, tiempo {a.tiempo:g}: {a.nota} {que}".encode("ascii", "ignore").decode()
        cv2.putText(img, linea, (20, 440 + 26 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.7, COLORES[a.tipo], 2)
    return img


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--listar", action="store_true", help="listar los puertos MIDI y salir")
    ap.add_argument("--partitura", help="MIDI de la partitura")
    ap.add_argument("--bpm", type=float, default=72.0, help="negras por minuto del metrónomo")
    ap.add_argument("--modelo", default="regla", help='carpeta de la red de configs/demo_midi.yaml, o "regla"')
    ap.add_argument("--puerto", help="nombre del puerto MIDI (por defecto, el primero)")
    ap.add_argument("--compases-cuenta", type=int, default=1, help="compases de metrónomo antes de empezar")
    ap.add_argument("--agregadas", default="emparejado", choices=["emparejado", "golpe_libre", "radio"])
    ap.add_argument("--salida", default="demo_vivo")
    ap.add_argument("--simular", help="MIDI grabado para reproducir como si se tocara (sin teclado)")
    ap.add_argument("--rapido", type=float, default=1.0, help="acelerar el tiempo (solo con --simular)")
    ap.add_argument("--sin-ventana", action="store_true")
    ap.add_argument("--sin-clic", action="store_true")
    ap.add_argument("--adelanto-clic", type=float, default=0.0, help="ms: si todo sale 'tarde' parejo, subirlo")
    a = ap.parse_args(argv)
    if a.listar:
        import mido

        print("\n".join(mido.get_input_names()) or "(ninguno)")
        return
    if not a.partitura:
        ap.error("falta --partitura")
    if a.rapido != 1.0 and not a.simular:
        ap.error("--rapido solo con --simular")

    from asistente.demo import EnVivo, partitura_en_segundos, predictor_de_ventana
    from asistente.reporte import resumen, texto_reporte

    part = partitura_en_segundos(a.partitura, a.bpm)
    s_compas = part["compas"] * 60.0 / part["bpm"]
    if a.modelo == "regla":
        pred, minp, tol = None, 3, 50.0
        print("sin red: regla sola con el posprocesado de E22-E24")
    else:
        cfg, pred = predictor_de_ventana(a.modelo)
        minp, tol = cfg.evaluacion.min_pasos_aviso, cfg.evaluacion.tol_ms
        if cfg.datos.detector != "simple":
            print(f"ATENCIÓN: esta red se entrenó con detectores '{cfg.datos.detector}', no con entradas del MIDI")
    vivo = EnVivo(part["notas"], part["bpm"], part["compas"], pred, min_pasos=minp, tol_ms=tol, agregadas=a.agregadas)
    fin_s = vivo.T * vivo.paso

    tocado = Tocado()
    reloj = Reloj(a.compases_cuenta * s_compas, a.rapido)
    puerto = simular_puerto(a.simular, tocado, reloj) if a.simular else escuchar_puerto(a.puerto, tocado, reloj)
    if not a.sin_clic:
        metronomo(
            reloj, a.bpm, int(round(s_compas * a.bpm / 60.0)), fin_s, a.adelanto_clic / 1000.0
        )  # negras por compás
    print(f"{part['compas_txt']} a {a.bpm:g} negras por minuto, {fin_s:.0f} s. Empieza después de "
          f"{a.compases_cuenta} compás(es) de cuenta.")  # fmt: skip

    avisos = []
    while reloj.ahora() < fin_s:
        t = reloj.ahora()
        nuevos = vivo.actualizar(tocado.notas(t), t)
        avisos += nuevos
        for x in nuevos:
            print(f"[{t:6.1f} s] compás {x.compas}, {x.texto()}  (retraso {t - x.t_s:.1f} s)")
        if not a.sin_ventana:
            import cv2

            cv2.imshow("Asistente de ritmo", dibujar(part["notas"], tocado.notas(t), avisos, t, a.bpm,
                                                     part["compas"], s_compas, avisos))  # fmt: skip
            if cv2.waitKey(30) & 0xFF in (27, ord("q")):
                break
        else:
            time.sleep(0.05 / a.rapido)
    t = reloj.ahora()
    avisos += vivo.terminar(tocado.notas(t))
    completo = vivo.reporte_completo()
    txt = texto_reporte(completo, resumen(completo, vivo.S), part["bpm"], part["compas"], part["compas_txt"])
    print("\n" + txt)

    salida = Path(a.salida)
    salida.mkdir(parents=True, exist_ok=True)
    guardar_midi(tocado.notas(t), salida / "tocado.mid")
    (salida / "reporte.md").write_text(f"# Demo en vivo\n\nModelo: `{a.modelo}`.\n\n```\n{txt}\n```\n", "utf-8")
    print(f"\nlo tocado en {salida / 'tocado.mid'} (su 0 s = el compás 1) y el reporte en {salida / 'reporte.md'}")
    if not a.sin_ventana:
        import cv2

        cv2.imshow("Asistente de ritmo", dibujar(part["notas"], tocado.notas(t), completo, min(t, fin_s - 2), a.bpm,
                                                 part["compas"], s_compas, completo, final=True))  # fmt: skip
        cv2.waitKey(0)
        cv2.destroyAllWindows()
    if puerto is not None:
        puerto.close()


def guardar_midi(notas, ruta):
    import pretty_midi

    pm = pretty_midi.PrettyMIDI()
    inst = pretty_midi.Instrument(0)
    inst.notes = [pretty_midi.Note(80, int(p), max(0.0, on), max(0.0, off)) for p, on, off in notas if off > 0]
    pm.instruments.append(inst)
    pm.write(str(ruta))


if __name__ == "__main__":
    main()
