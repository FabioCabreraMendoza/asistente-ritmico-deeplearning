"""PianoVAM: lectura de grabaciones y extracción de características con los detectores congelados.

Verificado contra el dataset real (29 de noviembre de 2026):
- `metadata.json` es un dict {"0": {...}, ..., "106": {...}}. Cada entrada tiene `record_time` (el
  nombre de la grabación, p. ej. "2024-02-14_19-10-09"), `split` (train 53, valid 9, test 9,
  ext-train 28, special(blurry) 7, special(4hands) 1), `P1_skill` (Beginner 10, Intermediate 27,
  Advanced 70), `P1_age` (20-29 o 30-39: no hay niños) y las esquinas del teclado como TEXTO
  "x, y" en `Point_LT`, `Point_RT`, `Point_RB`, `Point_LB` (en el notebook se pasaban sin convertir
  y `cv2.getPerspectiveTransform` habría fallado).
- Archivos: `MIDI/<record_time>.mid`, `Audio/`, `Video/`, `TSV/`, `Handskeleton/`, `Fingering/`.

Verificado (2/12/2026):
- `DetectorVideo` (V2N) carga sus pesos publicados y devuelve 'key hold' (ver la clase).
- La CRNN (`piano_transcription_inference` 0.0.6) devuelve `transcribe(...)["output_dict"]["reg_onset_output"]`
  de forma (cuadros a 100 por s, 88): está en su código fuente (inference.py, utilities.py).
Sin verificar todavía: correr los dos sobre grabaciones reales de PianoVAM (Colab) y el desfase audio/video.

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


def features_audio(wav_path, device=None, max_dur_s: float = 0.0):
    """Audio -> (T, 88) inicios de nota de la CRNN de ByteDance (`reg_onset_output`, 100 por s), reducidos a
    la rejilla de 40 ms con el máximo de cada 4 pasos (para no perder inicios)."""
    import librosa
    import torch
    from piano_transcription_inference import PianoTranscription, sample_rate

    if "t" not in _TRANS:
        device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        # Su inference.py usa torch.load sin weights_only; desde torch 2.6 el valor por defecto es True y el
        # checkpoint oficial (Zenodo, record 4034264) trae más que tensores. Se permite solo para esa carga.
        carga = torch.load
        torch.load = lambda *a, **k: carga(*a, **{"weights_only": False, **k})
        try:
            _TRANS["t"] = PianoTranscription(device=device, checkpoint_path=None)  # descarga de Zenodo (~165 MB)
        finally:
            torch.load = carga
    audio, _ = librosa.load(wav_path, sr=sample_rate, mono=True, duration=max_dur_s or None)
    salida = _TRANS["t"].transcribe(audio, "/tmp/_tmp_transcripcion.mid")["output_dict"]
    onset = salida["reg_onset_output"]  # (pasos a 100 por s, 88); clave verificada en su código fuente
    n = (len(onset) // 4) * 4
    return onset[:n].reshape(-1, 4, N_TECLAS).max(axis=1).astype(np.float32)  # 10 ms -> 40 ms


class DetectorVideo:
    """V2N congelado (Kim, Sohn, Nam y Lerch, ISMIR 2026; código MIT, pesos CC BY 4.0): video del teclado ->
    'key hold' (salida `frame_probs`) por tecla, a 25 fps.

    Verificado (2/12/2026): `v2n_pianovam.safetensors` (release v0.1 de github.com/yonghyunk1m/V2N, 113 MB)
    carga con strict=True en el modelo de `configs/oofv_1s` (28.2 M parámetros) y devuelve (B, 25, 88)
    por segundo de video. En CPU tarda ~5 s por segundo de video: usar GPU (Colab).

    Se reproduce la entrada que V2N vio al entrenar (su `data/preprocess_video.py` y su config de test):
    recorte por perspectiva a 800 x 144 con 100 px bajo las esquinas inferiores (`bottom_margin`), gris, 25 fps
    por grab/retrieve, JPEG de calidad 95, valores en [0, 1]; ventanas de 1 s (25 cuadros) cada 13 cuadros
    (0.5 s), y de cada ventana se conserva el centro (`stitch_center` de su predict.py).
    """

    def __init__(self, repo: str, pesos: str, device: str | None = None, lote: int = 2):  # lote de su config de test
        import sys

        import hydra
        import torch
        from omegaconf import OmegaConf
        from safetensors.torch import load_file

        if repo not in sys.path:
            sys.path.insert(0, repo)  # el modelo de V2N se importa de su repositorio (model.module, ...)
        cfg = OmegaConf.load(os.path.join(repo, "configs", "oofv_1s", "model", "default.yaml"))
        modelo = hydra.utils.instantiate(
            cfg.transcriber, feature_extractor=hydra.utils.instantiate(cfg.feature_extractor)
        )
        sd = load_file(pesos, device="cpu")
        if any(k.startswith("transcriber.") for k in sd):
            sd = {k.removeprefix("transcriber."): v for k, v in sd.items() if k.startswith("transcriber.")}
        modelo.load_state_dict(sd, strict=True)
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.modelo = modelo.to(self.device).eval()
        pre = OmegaConf.load(os.path.join(repo, "configs", "oofv_1s", "preprocess", "default.yaml")).video
        self.alto, self.ancho = int(pre.height), int(pre.width)
        self.margen, self.fps, self.jpeg = int(pre.bottom_margin), int(pre.target_fps), int(pre.jpeg_quality)
        self.ventana = self.fps  # 1 s
        self.paso = int(np.floor(0.5 * self.fps + 0.5))  # 0.5 s -> 13 cuadros, como su dataset de test
        self.lote = lote

    def cuadros(self, video_path: str, esquinas, max_dur_s: float = 0.0, margen: float | None = None) -> np.ndarray:
        """(T, 144, 800) uint8, como los ve V2N. `esquinas`: [LT, RT, RB, LB] en píxeles del video. `margen`: píxeles
        bajo las esquinas inferiores (por defecto los 100 de V2N, pensados para PianoVAM en 1080p, con un teclado de
        ~1670 px de ancho; con otra cámara conviene escalarlo al ancho del teclado, ver `scripts/demo_propia.py`)."""
        import cv2

        m = self.margen if margen is None else float(margen)
        lt, rt, rb, lb = (tuple(map(float, e)) for e in esquinas)
        src = np.array([lt, rt, [rb[0], rb[1] + m], [lb[0], lb[1] + m]], np.float32)
        dst = np.array([[0, 0], [self.ancho - 1, 0], [self.ancho - 1, self.alto - 1], [0, self.alto - 1]], np.float32)
        M = cv2.getPerspectiveTransform(src, dst)
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            raise RuntimeError(f"No se puede abrir el video: {video_path}")
        fps_in = float(cap.get(cv2.CAP_PROP_FPS))
        if not np.isfinite(fps_in) or fps_in + 1e-6 < self.fps:
            raise RuntimeError(f"FPS del video inválido o menor que {self.fps}: {fps_in}")
        tope = int(max_dur_s * self.fps) if max_dur_s else None
        out, i_in, i_out = [], -1, -1
        try:
            while cap.grab():
                i_in += 1
                if int(i_in / fps_in * self.fps) > i_out:  # mismo muestreo que V2N
                    ok, f = cap.retrieve()
                    if not ok or f is None:
                        raise RuntimeError(f"No se pudo leer el cuadro {i_in} de {video_path}")
                    i_out += 1
                    g = cv2.cvtColor(cv2.warpPerspective(f, M, (self.ancho, self.alto)), cv2.COLOR_BGR2GRAY)
                    ok, jpg = cv2.imencode(".jpg", g, [cv2.IMWRITE_JPEG_QUALITY, self.jpeg])
                    out.append(cv2.imdecode(jpg, cv2.IMREAD_GRAYSCALE))
                    if tope and len(out) >= tope:
                        break
        finally:
            cap.release()
        if not out:
            raise RuntimeError(f"No se extrajo ningún cuadro de {video_path}")
        return np.stack(out)

    def key_hold(self, cuadros: np.ndarray) -> np.ndarray:
        """(T, 144, 800) uint8 -> (T, 88) probabilidades de 'key hold' (frame_probs), ventanas centradas."""
        import torch

        T, W = len(cuadros), self.ventana
        x = cuadros if T >= W else np.concatenate([cuadros, np.repeat(cuadros[-1:], W - T, 0)])
        n = len(x)
        inicios = list(range(0, n - W + 1, self.paso))
        if inicios[-1] != n - W:
            inicios.append(n - W)  # última ventana pegada al final, como su dataset
        salidas = []
        with torch.no_grad():
            for a in range(0, len(inicios), self.lote):
                lote = np.stack([x[s : s + W] for s in inicios[a : a + self.lote]]).astype(np.float32) / 255.0
                p = self.modelo(pixel_values=torch.from_numpy(lote).to(self.device))["frame_probs"]
                salidas += list(p.float().cpu().numpy())
        sal = np.zeros((n, N_TECLAS), np.float32)
        for j, s in enumerate(inicios):  # se conserva el centro de cada ventana (stitch_center de V2N)
            ini = s if j == 0 else (s + inicios[j - 1] + W) // 2
            fin = s + W if j == len(inicios) - 1 else (s + W + inicios[j + 1]) // 2
            sal[ini:fin] = salidas[j][ini - s : fin - s]
        return sal[:T]


def features_video(video_path, esquinas, detector: DetectorVideo, max_dur_s: float = 0.0):
    """Video -> (T, 88) 'key hold' de V2N a 25 fps (la rejilla de 40 ms del proyecto)."""
    return detector.key_hold(detector.cuadros(video_path, esquinas, max_dur_s))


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


def desfase_av(V: np.ndarray, A: np.ndarray, max_pasos: int = 10) -> int:
    """Desfase entre video y audio, en pasos de 40 ms: el corrimiento de A que mejor coincide con los inicios
    que ve el video (subidas de 'key hold'). Positivo = el audio llega después que el video."""
    sube = np.clip(np.diff(V, axis=0, prepend=V[:1]), 0, None)
    T = min(len(sube), len(A))
    sube, A = sube[:T], A[:T]
    mejor, k_mejor = 0.0, 0  # sin coincidencia alguna (p. ej. audio vacío): 0
    for k in sorted(range(-max_pasos, max_pasos + 1), key=abs):  # ante un empate, el corrimiento más chico
        a, v = (A[k:], sube[: T - k]) if k >= 0 else (A[: T + k], sube[-k:])
        c = float((a * v).sum())
        if c > mejor:
            mejor, k_mejor = c, k
    return k_mejor


_DETECTOR: dict = {}


def detector_video() -> DetectorVideo:
    """V2N, cargado una sola vez. Rutas por variables de entorno (así no cambia la huella de la configuración):
    V2N_REPO (clon de github.com/yonghyunk1m/V2N) y V2N_PESOS (v2n_pianovam.safetensors)."""
    if "v" not in _DETECTOR:
        repo, pesos = os.environ.get("V2N_REPO"), os.environ.get("V2N_PESOS")
        if not repo or not pesos:
            raise RuntimeError("Definir V2N_REPO y V2N_PESOS (ver la celda de detectores reales del cuaderno)")
        _DETECTOR["v"] = DetectorVideo(repo, pesos)
    return _DETECTOR["v"]


def grabaciones_reales(cfg: Config, n: dict, device=None) -> dict:
    """Video y audio reales por V2N y la CRNN (feature extraction). Las salidas se guardan en
    `{raiz}/feats/` y no se recalculan. Se recorta a `datos.max_dur_s` (0 = completo)."""
    from huggingface_hub import hf_hub_download

    d = cfg.datos
    out = {}
    os.makedirs(f"{d.raiz}/feats", exist_ok=True)
    for split, lista in _elegir(cfg, n, requiere=("Audio", "Video", "MIDI")).items():
        out[split] = []
        for id_, rutas, esq in lista:
            if esq is None:
                print(f"{id_}: sin esquinas del teclado, se salta")
                continue
            cache = f"{d.raiz}/feats/{id_}_{int(d.max_dur_s)}s.npz"
            notas = _recortar(notas_midi_hf(rutas["MIDI"]), d.max_dur_s)
            if os.path.exists(cache):
                z = np.load(cache)
                V, A = z["V"], z["A"]
            else:
                A = features_audio(hf_hub_download(REPO, rutas["Audio"], repo_type="dataset"), device, d.max_dur_s)
                V = features_video(
                    hf_hub_download(REPO, rutas["Video"], repo_type="dataset"), esq, detector_video(), d.max_dur_s
                )
                np.savez_compressed(cache, V=V, A=A)
            print(f"{id_}: video {len(V)} pasos, audio {len(A)} pasos, desfase audio-video {desfase_av(V, A) * 40} ms")
            T = min(len(V), len(A))
            out[split].append(dict(id=id_, tocadas=notas, V=V[:T], A=A[:T], T=T, bpm=None, perfil="pianovam"))
    return out
