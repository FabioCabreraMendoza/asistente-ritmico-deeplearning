"""Demo con una grabación propia: webcam cenital + USB-MIDI, una partitura de Mutopia y metrónomo.

Tres pasos (en Colab con GPU; ver la sección "Demo con grabación propia" del cuaderno):

1. Encuadre: guarda un cuadro del video con una cuadrícula para leer las 4 esquinas del teclado y, con
   --esquinas, la imagen enderezada de 800 x 144 que verá V2N (debe parecerse a la de PianoVAM).
     python scripts/demo_propia.py cuadro --video prueba.mp4 --salida demo/
     python scripts/demo_propia.py cuadro --video prueba.mp4 --esquinas "x,y x,y x,y x,y" --salida demo/

2. Detectores: corre V2N y la CRNN y, si hay MIDI del teclado, mide su F1 contra lo que de verdad se tocó
   (en PianoVAM test: V2N 0.918, CRNN 0.969). Sirve para la prueba corta de 15 s antes de la toma final.
     python scripts/demo_propia.py detectores --video prueba.mp4 --esquinas "..." --midi prueba.mid --salida demo/

3. Reporte: lo que el asistente le dice al estudiante (compás, tiempo y ms), una figura y un clip con los avisos
   sobre el video. Con --midi, también los errores reales y cuántos acertó el asistente.
     python scripts/demo_propia.py reporte --video toma2.mp4 --esquinas "..." --midi toma2.mid \\
         --partitura datos/partituras/mutopia/BachJS/BWVAnh114/anna-magdalena-04/anna-magdalena-04.mid \\
         --bpm 72 --modelo <carpeta de la red de E27> --clip --salida demo/toma2

Cámara en mano: por defecto cada cuadro se lleva al encuadre del segundo --t-ref (5, el del cuadro donde se
leyeron las esquinas); con trípode, --sin-estabilizar ahorra ese paso.

Esquinas en el orden de PianoVAM: sup-izq, sup-der, inf-der, inf-izq del teclado (borde de las teclas blancas
más cercano al pianista abajo), en píxeles del video. Las grabaciones no se suben al repositorio.
Requiere ffmpeg, y para los pasos 2 y 3 V2N_REPO y V2N_PESOS (como en la celda de detectores reales).
"""

from __future__ import annotations

import argparse
import json
import subprocess
from pathlib import Path

import numpy as np

ANCHO_TECLADO_PIANOVAM = 1673.0  # mediana en las 107 grabaciones (metadata.json), video de 1920 x 1080
MARGEN_V2N = 100.0  # píxeles bajo las esquinas inferiores en el preprocesamiento de V2N (`bottom_margin`)
# BGR (OpenCV), los mismos colores que la figura: rojo, naranja, azul y morado de matplotlib
COLORES = {"omitida": (40, 39, 214), "agregada": (14, 127, 255), "tarde": (180, 119, 31), "temprano": (189, 103, 148)}
TEXTO_TIPO = {"omitida": "no se toco", "agregada": "de mas", "tarde": "tarde", "temprano": "antes"}


# --------------------------------------------------------------------------------- utilidades
def leer_esquinas(texto: str) -> list:
    pts = [tuple(float(v) for v in p.split(",")) for p in texto.replace(";", " ").split()]
    if len(pts) != 4:
        raise SystemExit('--esquinas necesita 4 puntos "x,y": sup-izq, sup-der, inf-der, inf-izq')
    return pts


def margen_para(esquinas, margen: float | None) -> float:
    """Los 100 px de V2N son para un teclado de ~1673 px de ancho: se escalan al ancho del teclado en este video."""
    if margen is not None:
        return margen
    lt, rt, rb, lb = esquinas
    ancho = (np.hypot(rt[0] - lt[0], rt[1] - lt[1]) + np.hypot(rb[0] - lb[0], rb[1] - lb[1])) / 2
    return MARGEN_V2N * ancho / ANCHO_TECLADO_PIANOVAM


def enderezar(cuadro, esquinas, margen: float):
    import cv2

    lt, rt, rb, lb = esquinas
    src = np.array([lt, rt, [rb[0], rb[1] + margen], [lb[0], lb[1] + margen]], np.float32)
    dst = np.array([[0, 0], [799, 0], [799, 143], [0, 143]], np.float32)
    g = cv2.warpPerspective(cuadro, cv2.getPerspectiveTransform(src, dst), (800, 144))
    return cv2.cvtColor(g, cv2.COLOR_BGR2GRAY)


def _video_legible(ruta: Path) -> bool:
    import cv2

    cap = cv2.VideoCapture(str(ruta))
    ok = cap.isOpened() and cap.read()[0]
    cap.release()
    return bool(ok)


def _ffmpeg(args: list, destino: Path):
    """Escribe primero en un archivo temporal y lo renombra al terminar: un corte a la mitad (o Drive) no deja un
    archivo a medias que parezca completo."""
    tmp = destino.with_name("tmp_" + destino.name)
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", *args, str(tmp)], check=True)
    tmp.replace(destino)


def estabilizar(entrada: Path, salida_v: Path, esquinas, t_ref: float = 5.0, fps: float = 30.0) -> float:
    """Para una cámara en mano: lleva cada cuadro al encuadre del cuadro de referencia (el segundo `t_ref`, donde se
    leyeron las esquinas). El teclado es plano, así que una homografía por cuadro, estimada con puntos ORB del
    teclado y su panel (RANSAC descarta las manos), lo devuelve a su lugar. Devuelve cuánto se movió la cámara
    (px, percentil 95 del corrimiento de las esquinas)."""
    import cv2

    cap = cv2.VideoCapture(str(entrada))
    W, H = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    esc = 960.0 / W  # los puntos se buscan en una copia de 960 px de ancho (más rápido)
    S = np.diag([esc, esc, 1.0])
    reducir = lambda f: cv2.resize(cv2.cvtColor(f, cv2.COLOR_BGR2GRAY), None, fx=esc, fy=esc)  # noqa: E731
    for _ in range(int(round(t_ref * fps)) + 1):  # leído en orden: saltar con set() puede caer en otro cuadro
        ok, ref = cap.read()
        if not ok:
            raise SystemExit(f"el video no llega al segundo {t_ref}")
    esq = np.array(esquinas, np.float32)
    centro = esq.mean(0)
    zona = (centro + 1.6 * (esq - centro)) * esc  # el teclado, el panel y un poco alrededor
    mascara = np.zeros((int(H * esc), int(W * esc)), np.uint8)
    cv2.fillConvexPoly(mascara, zona.astype(np.int32), 255)
    orb = cv2.ORB_create(4000)
    kp_r, des_r = orb.detectAndCompute(reducir(ref), mascara)
    bf = cv2.BFMatcher(cv2.NORM_HAMMING)
    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
    out = cv2.VideoWriter(str(salida_v), cv2.VideoWriter_fourcc(*"mp4v"), fps, (W, H))
    M, corr, perdidos = np.eye(3), [], 0
    while True:
        ok, f = cap.read()
        if not ok:
            break
        kp, des = orb.detectAndCompute(reducir(f), None)
        buenos = []
        if des is not None and len(kp) > 20:
            for par in bf.knnMatch(des_r, des, k=2):
                if len(par) == 2 and par[0].distance < 0.75 * par[1].distance:
                    buenos.append(par[0])
        Hs, inl = None, None
        if len(buenos) >= 15:
            de = np.float32([kp[m.trainIdx].pt for m in buenos])
            a = np.float32([kp_r[m.queryIdx].pt for m in buenos])
            Hs, inl = cv2.findHomography(de, a, cv2.RANSAC, 2.0)
        if Hs is not None and inl.sum() >= 15:
            M = np.linalg.inv(S) @ Hs @ S  # de este cuadro al de referencia, en píxeles del video
        else:
            perdidos += 1  # se mantiene la última corrección
        out.write(cv2.warpPerspective(f, M, (W, H)))
        donde = cv2.perspectiveTransform(esq[None], np.linalg.inv(M))[0]  # dónde estaban las esquinas en este cuadro
        corr.append(float(np.abs(donde - esq).max()))
    out.release()
    cap.release()
    mov = float(np.percentile(corr, 95)) if corr else 0.0
    print(f"estabilizado: la cámara se movió hasta {mov:.0f} px (percentil 95); cuadros sin corrección: {perdidos}"
          f" de {len(corr)}")  # fmt: skip
    return mov


def preparar_medios(video: str, salida: Path, audio: str | None, esquinas=None, t_ref: float = 5.0) -> tuple[str, str]:
    """Video a 30 cuadros por segundo constantes (muchas webcams y teléfonos graban con fps variable y el tiempo se
    corre), en H.264 de 8 bits (los iPhone graban HDR de 10 bits, que OpenCV puede no leer), y audio mono a 16 kHz
    (la entrada de la CRNN)."""
    salida.mkdir(parents=True, exist_ok=True)
    v_cfr, wav = salida / "video_30fps.mp4", salida / "audio_16k.wav"
    if v_cfr.exists() and not _video_legible(v_cfr):
        print(f"{v_cfr} quedó incompleto (corrida anterior cortada): se rehace")
        v_cfr.unlink()
    if not v_cfr.exists():
        print("convirtiendo el video a 30 fps...")
        _ffmpeg(["-i", video, "-an", "-vf", "fps=30,format=yuv420p", "-c:v", "libx264", "-crf", "18"], v_cfr)
        if not _video_legible(v_cfr):
            raise SystemExit(f"OpenCV no puede leer {v_cfr}; revisa el video original ({video})")
    if not wav.exists():
        _ffmpeg(["-i", audio or video, "-vn", "-ac", "1", "-ar", "16000"], wav)
    if esquinas is not None:  # cámara en mano: cada cuadro al encuadre del segundo t_ref
        v_est = salida / f"video_30fps_estable_t{t_ref:g}.mp4"
        if not v_est.exists() or not _video_legible(v_est):
            print(f"estabilizando el video al encuadre del segundo {t_ref:g}...")
            tmp = v_est.with_name("tmp_" + v_est.name)
            estabilizar(v_cfr, tmp, esquinas, t_ref)
            tmp.replace(v_est)
        return str(v_est), str(wav)
    return str(v_cfr), str(wav)


def detectores(a, salida: Path):
    """-> V, A (T,88) a 40 ms, con el desfase audio-video corregido. Se guardan en caché."""
    from asistente import pianovam
    from asistente.sintetico import desplazar

    esquinas = leer_esquinas(a.esquinas)
    margen = margen_para(esquinas, a.margen)
    cache = salida / "feats.npz"
    est = None if a.sin_estabilizar else a.t_ref
    clave = json.dumps(dict(video=str(Path(a.video).resolve()), esquinas=esquinas, margen=round(margen, 2), est=est))
    if cache.exists() and str(np.load(cache)["clave"]) == clave:
        z = np.load(cache)
        V, A = z["V"], z["A"]
    else:
        video, wav = preparar_medios(a.video, salida, a.audio, None if a.sin_estabilizar else esquinas, a.t_ref)
        print("CRNN (audio)...")
        A = pianovam.features_audio(wav)
        print(f"V2N (video), margen bajo el teclado {margen:.0f} px...")
        det = pianovam.detector_video()
        V = det.key_hold(det.cuadros(video, esquinas, margen=margen))
        np.savez_compressed(cache, V=V, A=A, clave=clave)
    T = min(len(V), len(A))
    V, A = V[:T], A[:T]
    k = pianovam.desfase_av(V, A)
    print(f"desfase audio-video: {k * 40} ms (positivo = el audio llega después); se corrige")
    return desplazar(V, k), A


def alinear_midi(tocadas, A, paso_s: float = 0.04):
    """El MIDI lo graba otro programa: su 0 s no es el del video. Se corre hasta coincidir con la CRNN."""
    from asistente.demo import correr_notas, mejor_corrimiento
    from asistente.partitura import notas_a_roll

    largo = int(np.ceil(tocadas[:, 2].max() / paso_s)) + 1
    _, onset = notas_a_roll(tocadas, largo, paso_s)
    k = mejor_corrimiento(onset, A, -largo, len(A))
    print(f"MIDI del teclado alineado con el audio: corrimiento {k * paso_s:+.2f} s")
    return correr_notas(tocadas, k * paso_s)


# --------------------------------------------------------------------------------- subcomandos
def cmd_cuadro(a):
    import cv2

    salida = Path(a.salida)
    salida.mkdir(parents=True, exist_ok=True)
    cap = cv2.VideoCapture(a.video)
    cap.set(cv2.CAP_PROP_POS_MSEC, a.t * 1000)
    ok, f = cap.read()
    if not ok:
        raise SystemExit(f"No se pudo leer el video en t = {a.t} s")
    alto, ancho = f.shape[:2]
    print(f"video {ancho} x {alto}, {cap.get(cv2.CAP_PROP_FPS):.1f} fps")
    g = f.copy()
    for x in range(0, ancho, 50):
        cv2.line(g, (x, 0), (x, alto), (0, 255, 255) if x % 100 == 0 else (0, 120, 120), 1)
        if x % 100 == 0:
            cv2.putText(g, str(x), (x + 2, 15), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 255), 1)
    for y in range(0, alto, 50):
        cv2.line(g, (0, y), (ancho, y), (0, 255, 255) if y % 100 == 0 else (0, 120, 120), 1)
        if y % 100 == 0:
            cv2.putText(g, str(y), (2, y - 3), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 255), 1)
    if a.esquinas:
        esquinas = leer_esquinas(a.esquinas)
        cv2.polylines(g, [np.array(esquinas, np.int32)], True, (0, 0, 255), 2)
        margen = margen_para(esquinas, a.margen)
        cv2.imwrite(str(salida / "vista_v2n.png"), enderezar(f, esquinas, margen))
        print(f"vista de V2N en {salida / 'vista_v2n.png'} (margen {margen:.0f} px): todo el teclado, horizontal,")
        print("las teclas blancas abajo y las negras arriba, como en PianoVAM")
    cv2.imwrite(str(salida / "cuadro.jpg"), g)
    print(f"cuadro con cuadrícula en {salida / 'cuadro.jpg'}")


def cmd_detectores(a):
    from asistente.demo import f1_detectores, notas_midi

    salida = Path(a.salida)
    V, A = detectores(a, salida)
    print(f"{len(V) * 0.04:.1f} s procesados")
    if not a.midi:
        print("Sin --midi no hay con qué comparar: revisar la figura (teclas encendidas del video).")
        dibujar_detectores(V, A, None, salida / "detectores.png")
        return
    tocadas = alinear_midi(notas_midi(a.midi), A)
    f = f1_detectores(V, A, tocadas)
    print(f"F1 contra el MIDI del teclado: V2N (key hold) {f['video']:.3f} · CRNN (inicios) {f['audio']:.3f}")
    print("Referencia en PianoVAM test: V2N 0.918 · CRNN 0.969. Si V2N queda muy abajo, revisar cámara y esquinas.")
    dibujar_detectores(V, A, tocadas, salida / "detectores.png")
    (salida / "detectores.json").write_text(json.dumps(f, indent=2))
    diagnostico_v2n(a, salida, V, tocadas)


def diagnostico_v2n(a, salida: Path, V, tocadas, paso: float = 0.04):
    """Si V2N rinde poco: ¿falla por zona del teclado, por momentos o por exceso de teclas encendidas? Y un mosaico
    de lo que ve V2N en varios momentos, con las divisiones de las teclas blancas, para ver si el teclado se corre."""
    import cv2

    from asistente.partitura import notas_a_roll

    T = len(V)
    frame, _ = notas_a_roll(tocadas, T, paso)
    y, p = frame.astype(bool), V > 0.5
    tp, fp, fn = (y & p).sum(), (~y & p).sum(), (y & ~p).sum()
    print(f"V2N: precisión {tp / max(tp + fp, 1):.2f}, recall {tp / max(tp + fn, 1):.2f} "
          "(recall bajo: no ve teclas hundidas; precisión baja: enciende teclas de más)")  # fmt: skip
    for nombre, cols in (("graves (hasta Mi4)", slice(0, 44)), ("agudas (Fa4 en adelante)", slice(44, 88))):
        yy, pp = y[:, cols], p[:, cols]
        tp, fp, fn = (yy & pp).sum(), (~yy & pp).sum(), (yy & ~pp).sum()
        if tp + fn:
            print(f"  {nombre}: F1 {2 * tp / max(2 * tp + fp + fn, 1):.2f}, recall {tp / (tp + fn):.2f}")
    tramos = [f"{i * 10}-{i * 10 + 10} s: {2 * (y[a:b] & p[a:b]).sum() / max(y[a:b].sum() + p[a:b].sum(), 1):.2f}"
              for i, (a, b) in enumerate((k, min(k + 250, T)) for k in range(0, T, 250))]  # fmt: skip
    print("  F1 por tramo de 10 s: " + " · ".join(tramos))
    est = salida / f"video_30fps_estable_t{a.t_ref:g}.mp4"
    video = est if (not a.sin_estabilizar and est.exists()) else salida / "video_30fps.mp4"
    esquinas, margen = leer_esquinas(a.esquinas), margen_para(leer_esquinas(a.esquinas), a.margen)
    cap = cv2.VideoCapture(str(video))
    filas = []
    for t in np.linspace(2.0, max(2.0, T * paso - 2.0), 6):
        cap.set(cv2.CAP_PROP_POS_MSEC, t * 1000)
        ok, f = cap.read()
        if not ok:
            continue
        g = cv2.cvtColor(enderezar(f, esquinas, margen), cv2.COLOR_GRAY2BGR)
        for i in range(53):  # divisiones de las 52 teclas blancas, donde V2N las espera
            x = int(round(i * 799 / 52))
            cv2.line(g, (x, 0), (x, 20), (0, 0, 255), 1)
        cv2.putText(g, f"{t:.0f} s", (5, 138), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 1)
        filas.append(g)
    cap.release()
    if filas:
        cv2.imwrite(str(salida / "vistas_v2n.jpg"), np.vstack(filas))
        print(
            f"lo que ve V2N en 6 momentos: {salida / 'vistas_v2n.jpg'} (marcas rojas: dónde espera cada tecla blanca)"
        )


def cmd_reporte(a):
    from asistente.constantes import UNIDAD_DEV_MS
    from asistente.demo import correr_notas, eventos_reales, mejor_corrimiento, notas_midi, partitura_en_segundos
    from asistente.linea_base import predecir_regla
    from asistente.metricas import emparejar_avisos
    from asistente.partitura import etiquetas_completas, notas_a_roll
    from asistente.reporte import construir_reporte, reporte_hibrido, resumen, texto_reporte

    paso = 0.04
    salida = Path(a.salida)
    V, A = detectores(a, salida)
    part = partitura_en_segundos(a.partitura, a.bpm)
    tocadas = alinear_midi(notas_midi(a.midi), A) if a.midi else None

    # El 0 s de la partitura (primer pulso del compás 1) en el reloj del video.
    largo = int(np.ceil(part["dur_s"] / paso)) + 1
    _, on_part = notas_a_roll(part["notas"], largo, paso)
    if a.inicio is not None:
        k0 = int(round(a.inicio / paso))
    else:
        ref = notas_a_roll(tocadas, len(A), paso)[1] if tocadas is not None else A
        k0 = mejor_corrimiento(on_part, ref, 0, max(0, len(A) - 1))
    print(f"la partitura empieza en t = {k0 * paso:.2f} s del video")
    T = min(len(A) - k0, largo + int(2.0 / paso))
    V, A = V[k0 : k0 + T], A[k0 : k0 + T]
    S, _ = notas_a_roll(part["notas"], T, paso)
    X = np.concatenate([V, A, S], axis=1).astype(np.float32)
    bpm, compas, cifra = part["bpm"], part["compas"], part["compas_txt"]

    # Red (o la regla sola) -> reporte
    est_r, dev_r = predecir_regla(X, paso, ancla="partitura")
    if a.modelo == "regla":
        estado, dev_red, origen, ms, minp, tol = (
            est_r,
            None,
            "regla con el posprocesado de E22-E24 (sin red)",
            "regla",
            1,
            50.0,
        )
    else:
        from asistente.reevaluar import cargar_red

        cfg, pred, commit, _ = cargar_red(a.modelo)
        estado, dev_red = pred(X)
        ms, minp, tol = "promedio", cfg.evaluacion.min_pasos_aviso, cfg.evaluacion.tol_ms
        origen = f"red de `{a.modelo}` (commit del modelo {commit})"
    dicho = reporte_hibrido(estado, X, bpm, compas, paso, tol, minp, dev_red=dev_red, ms=ms, agregadas=a.agregadas)
    regla = construir_reporte(est_r, dev_r * UNIDAD_DEV_MS, bpm, compas, paso, tol, 1, partitura=S, por_nota=True)
    txt = texto_reporte(dicho, resumen(dicho, S), bpm, compas, cifra)
    print("\n" + txt + "\n")

    md = [
        "# Demo con grabación propia",
        "",
        f"Partitura: `{Path(a.partitura).name}` a {a.bpm:g} negras por minuto ({cifra}). Modelo: {origen}; "
        f'avisos "de más": `{a.agregadas}`. La partitura empieza en t = {k0 * paso:.2f} s del video.',
        "",
        "## Lo que el asistente le dice al estudiante",
        "",
        "```",
        txt,
        "```",
    ]
    metricas = {}
    if tocadas is not None:
        toc = correr_notas(tocadas, -k0 * paso)
        ev = eventos_reales(part["notas"], toc, a.radio_ms)
        est, dv, m = etiquetas_completas(ev, T, paso, "partitura")
        real = construir_reporte(est, dv * UNIDAD_DEV_MS, bpm, compas, paso, tol, mask_inicio=m)

        def comparar(lista):
            par = [(x.tipo, x.tecla, x.paso) for x in lista]
            return emparejar_avisos(par, [(x.tipo, x.tecla, x.paso) for x in real], 2)["global"]

        g, gr = comparar(dicho), comparar(regla)
        metricas = dict(avisos=len(dicho), errores_reales=len(real), f1=g["f1"], precision=g["precision"],
                        recall=g["recall"], f1_regla=gr["f1"])  # fmt: skip
        print(f"errores reales (MIDI del teclado): {len(real)} · avisos: {len(dicho)}")
        print(
            f"precisión {g['precision']:.2f}, recall {g['recall']:.2f}, F1 {g['f1']:.2f} (regla sola: {gr['f1']:.2f})"
        )
        md += [
            "",
            "## Lo que realmente pasó (MIDI del teclado contra la partitura)",
            "",
            "```",
            texto_reporte(real, resumen(real, S), bpm, compas, cifra),
            "```",
            "",
            f"**Coincidencia** (mismo tipo, misma tecla y ±80 ms): precisión {g['precision']:.2f}, recall "
            f"{g['recall']:.2f}, F1 {g['f1']:.2f}. Regla sola, sin red: F1 {gr['f1']:.2f}. Es una sola grabación: "
            "las cifras confiables son las de E25 a E27.",
        ]
    (salida / "reporte.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    (salida / "reporte.json").write_text(
        json.dumps(dict(inicio_s=k0 * paso, metricas=metricas, avisos=[vars(x) for x in dicho]), indent=2, default=str)
    )
    dibujar_reporte(part, toc if tocadas is not None else None, A, dicho, T, salida / "reporte.png", paso)
    print(f"reporte en {salida / 'reporte.md'} y figura en {salida / 'reporte.png'}")
    if a.clip:
        hacer_clip(a, salida, dicho, k0 * paso, T * paso, part["compas"] * 60.0 / part["bpm"])


# --------------------------------------------------------------------------------- figuras y clip
def _eje_notas(ax, alturas):
    from asistente.reporte import nombre_nota

    lo, hi = int(min(alturas)) - 1, int(max(alturas)) + 1
    ticks = [p for p in range(lo, hi + 1) if p % 12 in (0, 4, 7)]
    ax.set_yticks(ticks, [nombre_nota(p - 21) for p in ticks])
    ax.set_ylim(lo - 0.5, hi + 0.5)


def dibujar_detectores(V, A, tocadas, ruta: Path, paso: float = 0.04):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    T = len(V)
    fig, ax = plt.subplots(figsize=(12, 5))
    ax.imshow(V.T, origin="lower", aspect="auto", cmap="Greys", extent=(0, T * paso, 20.5, 108.5), vmin=0, vmax=1)
    i, k = np.nonzero(A > 0.5)
    ax.scatter(i * paso, k + 21, s=10, c="tab:orange", label="inicio (CRNN)")
    if tocadas is not None:
        for p, on, off in tocadas:
            ax.plot([on, off], [p, p], c="tab:blue", lw=1, alpha=0.7)
        ax.plot([], [], c="tab:blue", label="MIDI del teclado")
        _eje_notas(ax, tocadas[:, 0])
    ax.set_xlabel("segundos")
    ax.set_title("Gris: tecla hundida según V2N (video)")
    ax.legend(loc="upper right")
    fig.tight_layout()
    fig.savefig(ruta, dpi=120)
    print(f"figura en {ruta}")


def dibujar_reporte(part, tocadas, A, avisos, T, ruta: Path, paso: float = 0.04):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    colores = {"omitida": "tab:red", "agregada": "tab:orange", "tarde": "tab:blue", "temprano": "tab:purple"}
    fig, ax = plt.subplots(figsize=(14, 5))
    for p, on, off in part["notas"]:
        ax.add_patch(plt.Rectangle((on, p - 0.4), off - on, 0.8, color="0.85"))
    if tocadas is not None:
        for p, on, off in tocadas:
            ax.plot([on, off], [p, p], c="0.3", lw=1.5)
    else:
        i, k = np.nonzero(A > 0.5)
        ax.scatter(i * paso, k + 21, s=6, c="0.3")
    for x in avisos:
        ax.scatter(x.t_s, x.tecla + 21, s=70, facecolors="none", edgecolors=colores[x.tipo], linewidths=2)
    s_compas = part["compas"] * 60.0 / part["bpm"]
    for c in range(int(T * paso / s_compas) + 1):
        ax.axvline(c * s_compas, c="0.9", lw=0.8, zorder=0)
        ax.text(c * s_compas + 0.05, 1.01, str(c + 1), transform=ax.get_xaxis_transform(), fontsize=7, color="0.4")
    for t, c in colores.items():
        ax.scatter([], [], facecolors="none", edgecolors=c, label=TEXTO_TIPO[t].replace("no se toco", "no se tocó")
                   .replace("de mas", "de más"))  # fmt: skip
    _eje_notas(ax, part["notas"][:, 0])
    ax.set_xlim(0, T * paso)
    ax.set_xlabel("segundos desde el compás 1 (los números de arriba son los compases)")
    ax.set_title("Gris claro: partitura · línea oscura: lo tocado · círculos: avisos del asistente", pad=16)
    ax.legend(loc="upper right", fontsize=8)
    fig.tight_layout()
    fig.savefig(ruta, dpi=130)


def hacer_clip(a, salida: Path, avisos, inicio_s: float, dur_s: float, s_compas: float):
    """Video con cada aviso escrito encima y la tecla marcada, desde 1 s antes del compás 1, con el audio."""
    import cv2

    from asistente.demo import posicion_tecla

    esquinas = np.array(leer_esquinas(a.esquinas), np.float64)
    lt, rt, rb, lb = esquinas
    video, wav = preparar_medios(a.video, salida, a.audio, None if a.sin_estabilizar else esquinas.tolist(), a.t_ref)
    cap = cv2.VideoCapture(video)
    fps = cap.get(cv2.CAP_PROP_FPS)
    t0 = max(0.0, inicio_s - 1.0)
    cap.set(cv2.CAP_PROP_POS_MSEC, t0 * 1000)
    ancho, alto = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    mudo = salida / "clip_mudo.mp4"
    out = cv2.VideoWriter(str(mudo), cv2.VideoWriter_fourcc(*"mp4v"), fps, (ancho, alto))
    n = int((dur_s + 1.0) * fps)
    for j in range(n):
        ok, f = cap.read()
        if not ok:
            break
        t = t0 + j / fps - inicio_s  # segundos desde el compás 1
        activos = [x for x in avisos if x.t_s - 0.2 <= t <= x.t_s + 1.5]
        for x in activos:
            u = posicion_tecla(x.tecla)
            arriba, abajo = lt + u * (rt - lt), lb + u * (rb - lb)
            cv2.line(f, tuple(map(int, arriba)), tuple(map(int, abajo)), COLORES[x.tipo], 4)
        cv2.rectangle(f, (0, 0), (ancho, 34 + 30 * len(activos)), (0, 0, 0), -1)
        compas_txt = f"compas {int(t // s_compas) + 1}" if t >= 0 else "cuenta"
        cv2.putText(f, f"t = {t:5.1f} s   {compas_txt}", (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
        for i, x in enumerate(activos):
            que = TEXTO_TIPO[x.tipo] + (f" {abs(x.ms):.0f} ms" if x.ms is not None else "")
            linea = f"compas {x.compas}, tiempo {x.tiempo:g}: {x.nota} {que}"
            linea = linea.encode("ascii", "ignore").decode()  # cv2 no dibuja tildes
            cv2.putText(f, linea, (10, 58 + 30 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.8, COLORES[x.tipo], 2)
        out.write(f)
    out.release()
    cap.release()
    clip = salida / "clip.mp4"
    subprocess.run(
        ["ffmpeg", "-y", "-loglevel", "error", "-i", str(mudo), "-ss", f"{t0:.3f}", "-i", wav, "-c:v", "libx264",
         "-pix_fmt", "yuv420p", "-c:a", "aac", "-shortest", str(clip)],
        check=True,
    )  # fmt: skip
    mudo.unlink()
    print(f"clip en {clip}")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    comunes = argparse.ArgumentParser(add_help=False)
    comunes.add_argument("--video", required=True)
    comunes.add_argument("--salida", default="demo")
    comunes.add_argument("--esquinas", help='"x,y x,y x,y x,y": sup-izq, sup-der, inf-der, inf-izq del teclado')
    comunes.add_argument("--margen", type=float, help="px bajo el teclado (por defecto, escalado desde V2N)")
    c = sub.add_parser("cuadro", parents=[comunes], help="cuadro con cuadrícula y vista de V2N")
    c.add_argument("--t", type=float, default=5.0, help="segundo del video")
    for nombre in ("detectores", "reporte"):
        s = sub.add_parser(nombre, parents=[comunes])
        s.add_argument("--audio", help="audio aparte (si no, el del video)")
        s.add_argument("--midi", help="MIDI grabado del teclado por USB")
        s.add_argument("--t-ref", type=float, default=5.0, help="segundo del cuadro con el que se leyeron las esquinas")
        s.add_argument("--sin-estabilizar", action="store_true", help="cámara en trípode: no corregir el movimiento")
    r = sub.choices["reporte"]
    r.add_argument("--partitura", required=True, help="MIDI de la partitura")
    r.add_argument("--bpm", type=float, required=True, help="negras por minuto del metrónomo")
    r.add_argument("--modelo", default="regla", help='carpeta de una red guardada (con --guardar-modelo) o "regla"')
    r.add_argument("--agregadas", default="golpe_libre", choices=["emparejado", "golpe_libre", "radio"])
    r.add_argument("--inicio", type=float, help="segundo del video del compás 1 (por defecto, se estima)")
    r.add_argument("--radio-ms", type=float, default=350.0, help="más lejos que esto: no tocada + de más")
    r.add_argument("--clip", action="store_true", help="video con los avisos encima")
    a = ap.parse_args(argv)
    if a.cmd != "cuadro" and not a.esquinas:
        ap.error("--esquinas es obligatorio (sacarlas con el subcomando cuadro)")
    {"cuadro": cmd_cuadro, "detectores": cmd_detectores, "reporte": cmd_reporte}[a.cmd](a)


if __name__ == "__main__":
    main()
