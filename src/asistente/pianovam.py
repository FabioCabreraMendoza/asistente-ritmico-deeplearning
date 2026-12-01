"""PianoVAM: lectura de grabaciones y extracción de características con los detectores congelados.

Verificado contra el dataset real (29 de noviembre de 2026):
- `metadata.json` es un dict {"0": {...}, ..., "106": {...}}. Cada entrada tiene `record_time` (el
  nombre de la grabación, p. ej. "2024-02-14_19-10-09"), `split` (train 53, valid 9, test 9,
  ext-train 28, special(blurry) 7, special(4hands) 1), `P1_skill` (Beginner 10, Intermediate 27,
  Advanced 70), `P1_age` (20-29 o 30-39: no hay niños) y las esquinas del teclado como TEXTO
  "x, y" en `Point_LT`, `Point_RT`, `Point_RB`, `Point_LB` (en el notebook se pasaban sin convertir
  y `cv2.getPerspectiveTransform` habría fallado).
- Archivos: `MIDI/<record_time>.mid`, `Audio/`, `Video/`, `TSV/`, `Handskeleton/`, `Fingering/`.

Sin verificar todavía:
- `DetectorVideo` está sin completar (pendiente 2, rama feature/adaptador-v2n).
- La clave 'reg_onset_output' de la CRNN (pendiente 4, rama feature/sincronizacion-av).

Fuentes:
- `pianovam`: video y audio reales por V2N y la CRNN (feature extraction, se guarda en caché).
- `pianovam_midi`: notas reales de PianoVAM (MIDI) con detectores SIMULADOS calibrados. Paso
  intermedio que permite entrenar con interpretaciones humanas reales antes de tener V2N listo.
"""

from __future__ import annotations

import json
import os

import numpy as np

from .config import Config
from .constantes import N_TECLAS
from .sintetico import PERFILES, audio_calibrado, desplazar, video_calibrado

REPO = "PianoVAM/PianoVAM_v1"  # licencia CC BY-NC 4.0 (uso no comercial)


# --------------------------------------------------------------------------------- índice y splits
def indexar_pianovam() -> dict:
    from huggingface_hub import list_repo_files

    idx: dict = {}
    for a in list_repo_files(REPO, repo_type="dataset"):
        partes = a.split("/")
        if len(partes) >= 2 and partes[-2] in ("Audio", "Video", "MIDI", "TSV"):
            idx.setdefault(os.path.splitext(partes[-1])[0], {})[partes[-2]] = a
    return idx


def leer_metadata():
    from huggingface_hub import hf_hub_download

    with open(hf_hub_download(REPO, "metadata.json", repo_type="dataset"), encoding="utf-8") as f:
        return json.load(f)


def entradas_metadata(meta):
    return list(meta.values()) if isinstance(meta, dict) else list(meta)


ESQUINAS = ("Point_LT", "Point_RT", "Point_RB", "Point_LB")  # sup-izq, sup-der, inf-der, inf-izq


def _punto(texto) -> list:
    """'121, 355' -> [121.0, 355.0] (también acepta listas por si cambia el formato)."""
    if isinstance(texto, str):
        return [float(v) for v in texto.split(",")]
    return [float(v) for v in texto]


def entrada_de(meta, id_) -> dict | None:
    for e in entradas_metadata(meta):
        if isinstance(e, dict) and e.get("record_time") == id_:
            return e
    return None


def split_y_esquinas(meta, id_):
    """(split, esquinas (4,2) en píxeles del video 1080p, o None si faltan)."""
    e = entrada_de(meta, id_)
    if e is None:
        return None, None
    if not all(e.get(k) for k in ESQUINAS):
        return e.get("split"), None
    return e.get("split"), [_punto(e[k]) for k in ESQUINAS]


def resumen_metadata(meta) -> dict:
    """Conteos por split, nivel y edad (sin nombres de los pianistas)."""
    from collections import Counter

    E = entradas_metadata(meta)
    return {k: dict(Counter(str(e.get(k)) for e in E)) for k in ("split", "P1_skill", "P1_age", "performance_method")}


# --------------------------------------------------------------------------------- notas
def notas_desde_midi(path) -> np.ndarray:
    import pretty_midi

    pm = pretty_midi.PrettyMIDI(path)
    n = [(x.pitch, x.start, x.end) for inst in pm.instruments if not inst.is_drum for x in inst.notes]
    return np.array(sorted(n, key=lambda a: a[1]), dtype=np.float64).reshape(-1, 3)


def notas_midi_hf(ruta: str, descargar=None) -> np.ndarray:
    """Baja `ruta` de PianoVAM (Hugging Face) y lee sus notas.

    Si el archivo de la caché está dañado (visto en Colab con la caché en Drive: "MThd not found"),
    lo baja de nuevo con `force_download=True`. Si sigue sin leerse, falla con el nombre del archivo.
    `descargar` permite reemplazar `hf_hub_download` en las pruebas.
    """
    if descargar is None:
        from huggingface_hub import hf_hub_download as descargar
    try:
        return notas_desde_midi(descargar(REPO, ruta, repo_type="dataset"))
    except Exception as e1:  # pretty_midi/mido lanzan OSError, EOFError, KeyError... según el daño
        print(f"[PianoVAM] {ruta} no se pudo leer ({type(e1).__name__}: {e1}); se descarga de nuevo")
        try:
            return notas_desde_midi(descargar(REPO, ruta, repo_type="dataset", force_download=True))
        except Exception as e2:
            raise RuntimeError(
                f"El MIDI {ruta} de PianoVAM sigue dañado tras descargarlo de nuevo ({e2}). "
                "Si la caché de Hugging Face está en Drive, muévela al disco local (HF_HOME=/content/hf)."
            ) from e2


# --------------------------------------------------------------------------------- detectores
_TRANS: dict = {}


def features_audio(wav_path, device="cuda"):
    import librosa
    from piano_transcription_inference import PianoTranscription, sample_rate

    if "t" not in _TRANS:
        _TRANS["t"] = PianoTranscription(device=device, checkpoint_path=None)  # descarga de Zenodo
    audio, _ = librosa.load(wav_path, sr=sample_rate, mono=True)
    salida = _TRANS["t"].transcribe(audio, "/tmp/_tmp_transcripcion.mid")["output_dict"]
    print("claves de la CRNN:", list(salida.keys()))  # verificar 'reg_onset_output'
    onset = salida["reg_onset_output"]  # (pasos a 100 por s, 88)
    n = (len(onset) // 4) * 4
    return onset[:n].reshape(-1, 4, N_TECLAS).max(axis=1).astype(np.float32)  # 10 ms -> 40 ms


class DetectorVideo:
    # COMPLETAR (rama feature/adaptador-v2n): clonar github.com/yonghyunk1m/V2N, leer su README,
    # cargar v2n_pianovam.safetensors y devolver 'key hold' para un segmento de 25 fotogramas.
    def __init__(self):
        raise NotImplementedError("Completar con el código del repositorio de V2N.")

    def segmento(self, seg):
        # seg: (25, 144, 800) float32 en [0,1] -> (25, 88) probabilidades de 'key hold'
        raise NotImplementedError


def frames_teclado(video_path, esquinas, W=800, H=144):
    import cv2

    cap = cv2.VideoCapture(video_path)
    fps = cap.get(cv2.CAP_PROP_FPS)
    dst = np.float32([[0, 0], [W - 1, 0], [W - 1, H - 1], [0, H - 1]])
    M = cv2.getPerspectiveTransform(np.float32(esquinas), dst)  # sup-izq, sup-der, inf-der, inf-izq
    frames, i, k = [], 0, 0
    while True:
        if not cap.grab():
            break
        if i == int(round(k * fps / 25.0)):  # remuestrea a 25 fps
            ok, f = cap.retrieve()
            if not ok:
                break
            g = cv2.cvtColor(cv2.warpPerspective(f, M, (W, H)), cv2.COLOR_BGR2GRAY)
            frames.append(g.astype(np.float32) / 255.0)
            k += 1
        i += 1
    cap.release()
    return np.stack(frames)


def features_video(video_path, esquinas, detector):
    frames = frames_teclado(video_path, esquinas)
    T = len(frames)
    pad = np.pad(frames, ((6, 25), (0, 0), (0, 0)), mode="edge")
    sal = np.zeros((T, N_TECLAS), np.float32)
    for ini in range(0, T, 12):  # segmentos de 1 s, se conserva el centro de 12 pasos
        p = detector.segmento(pad[ini : ini + 25])
        sal[ini : ini + 12] = p[6:18][: max(0, min(12, T - ini))]
    return sal


# --------------------------------------------------------------------------------- fuentes
def _elegir(cfg: Config, n: dict, requiere=("MIDI",)):
    """Elige grabaciones por split de metadata.json (por grabación, nunca por ventana).
    `datos.niveles` filtra por P1_skill (p. ej. [Beginner]); `train` puede sumar `ext-train` si se pide."""
    idx, meta = indexar_pianovam(), leer_metadata()
    print("PianoVAM:", resumen_metadata(meta))
    niveles = set(cfg.datos.niveles)
    origen = {
        "train": {"train"} | ({"ext-train"} if cfg.datos.usar_ext_train else set()),
        "valid": {"valid"},
        "test": {"test"},
    }
    elegidas = {s: [] for s in n}
    for id_, rutas in sorted(idx.items()):
        if not all(c in rutas for c in requiere):
            continue
        e = entrada_de(meta, id_)
        if e is None or (niveles and e.get("P1_skill") not in niveles):
            continue
        split, esq = split_y_esquinas(meta, id_)
        for destino, fuentes in origen.items():
            if split in fuentes and destino in elegidas and len(elegidas[destino]) < n[destino]:
                elegidas[destino].append((id_, rutas, esq))
    for s_, lista in elegidas.items():
        print(f"  {s_}: {len(lista)} grabaciones")
    return elegidas


def _recortar(notas: np.ndarray, max_dur_s: float) -> np.ndarray:
    """Se queda con las notas que empiezan antes de max_dur_s (0 = sin recorte)."""
    if not max_dur_s:
        return notas
    notas = notas[notas[:, 1] < max_dur_s].copy()
    notas[:, 2] = np.minimum(notas[:, 2], max_dur_s)
    return notas


def grabaciones_midi_con_detectores_simulados(cfg: Config, n: dict) -> dict:
    d, pf = cfg.datos, PERFILES["pianovam"]
    out = {}
    for j, (split, lista) in enumerate(_elegir(cfg, n).items()):
        rng = np.random.default_rng([d.semilla_datos, 10 + j])
        out[split] = []
        for id_, rutas, _ in lista:
            notas = _recortar(notas_midi_hf(rutas["MIDI"]), d.max_dur_s)
            T = int(np.ceil((notas[:, 2].max() + 1.0) / d.paso_s))
            V, A = video_calibrado(notas, T, d.paso_s, rng, pf), audio_calibrado(notas, T, d.paso_s, rng, pf)
            if split != "train":
                V = desplazar(V, int(round(d.desfase_av_ms_eval / 1000.0 / d.paso_s)))
            out[split].append(dict(id=id_, tocadas=notas, V=V, A=A, T=T, bpm=None, perfil="pianovam"))
    return out


def grabaciones_reales(cfg: Config, n: dict, device="cuda") -> dict:
    from huggingface_hub import hf_hub_download

    detector = DetectorVideo()
    out = {}
    os.makedirs(f"{cfg.datos.raiz}/feats", exist_ok=True)
    for split, lista in _elegir(cfg, n, requiere=("Audio", "Video", "MIDI")).items():
        out[split] = []
        for id_, rutas, esq in lista:
            if esq is None:
                continue
            cache = f"{cfg.datos.raiz}/feats/{id_}.npz"
            notas = notas_midi_hf(rutas["MIDI"])
            if os.path.exists(cache):
                z = np.load(cache)
                V, A = z["V"], z["A"]
            else:
                A = features_audio(hf_hub_download(REPO, rutas["Audio"], repo_type="dataset"), device)
                V = features_video(hf_hub_download(REPO, rutas["Video"], repo_type="dataset"), esq, detector)
                np.savez_compressed(cache, V=V, A=A)
            print(f"{id_}: video {len(V)} pasos, audio {len(A)} pasos (si difieren mucho, hay desfase)")
            T = min(len(V), len(A))
            out[split].append(dict(id=id_, tocadas=notas, V=V[:T], A=A[:T], T=T, bpm=None, perfil="pianovam"))
    return out
