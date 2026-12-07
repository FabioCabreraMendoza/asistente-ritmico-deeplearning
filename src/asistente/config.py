"""Configuración de un experimento: un YAML por corrida.

Cada sección es un dataclass con valores por defecto (los del notebook original). Un YAML solo
escribe lo que cambia. Las claves desconocidas dan error, para que un error de tipeo en un
hiperparámetro no pase desapercibido (p. ej. `oclto: 256` en lugar de `oculto`).
"""

from __future__ import annotations

import copy
import hashlib
import json
from dataclasses import asdict, dataclass, field, fields, is_dataclass
from pathlib import Path

import yaml


@dataclass
class Datos:
    fuente: str = "sintetica"  # sintetica | partituras | mixta (sintetica + partituras) | pianovam_midi | pianovam |
    #                            maestro_midi; varias fuentes de interpretaciones reales se combinan con "+"
    #                            (p. ej. pianovam_midi+maestro_midi: se reparten las grabaciones en partes iguales)
    fuente_eval: str = ""  # fuente de valid y test si es distinta de la de entrenamiento ("" = la misma)
    dir_partituras: str = "datos/partituras"  # MIDI de Mutopia (scripts/descargar_partituras.py)
    dir_maestro: str = "datos/maestro/maestro-v3.0.0"  # MAESTRO v3, solo MIDI (fuente maestro_midi)
    semilla_datos: int = 0  # fija las grabaciones y los errores de valid/test: todas las variantes se
    #                        evalúan sobre exactamente los mismos datos. `semilla` cambia la inicialización.
    n_train: int = 6
    n_valid: int = 2
    n_test: int = 2
    dur_s: float = 60.0  # duración de cada grabación sintética
    perfil_train: str = "adulto"  # adulto | nino | mixto (ver sintetico.PERFILES)
    perfil_eval: str = "adulto"  # perfil de valid y test (para medir cambio de dominio)
    detector: str = "calibrado"  # calibrado | simple (el del notebook original)
    paso_s: float = 0.04  # rejilla común: 40 ms = 25 fps
    ventana: int = 50  # pasos por ventana (2 s)
    salto: int = 25  # pasos entre ventanas (1 s)
    desfase_av_ms_eval: float = 0.0  # desfase fijo audio/video en valid/test (sincronización imperfecta)
    niveles: tuple = ()  # PianoVAM: filtrar por P1_skill, p. ej. [Beginner] (lo más parecido a un estudiante)
    usar_ext_train: bool = False  # PianoVAM: sumar el split ext-train al entrenamiento
    max_dur_s: float = 0.0  # PianoVAM: recortar cada grabación a sus primeros N s (0 = completa)
    raiz: str = "/content/drive/MyDrive/asistente_ritmo"  # caché de características (modo pianovam)


@dataclass
class Simulacion:
    """Errores simulados.

    modo desde_tocado (notebook, el único posible con PianoVAM): la partitura se fabrica alterando lo que
    se tocó; el jitter natural queda absorbido en la partitura.
    modo desde_partitura (metrónomo, como en clase): la partitura con BPM y compás es la referencia y se
    simula lo que toca el estudiante; el atraso respecto al clic sí se mide.
    """

    modo: str = "desde_tocado"
    p_omit: float = 0.08
    p_agr: float = 0.08
    p_desv: float = 0.15
    desv_ms: tuple = (60.0, 300.0)
    resortear_por_epoca: bool = True


@dataclass
class Aumentos:
    """Aumento de datos, solo en entrenamiento."""

    desfase_av_ms: float = 0.0  # desfase aleatorio uniforme en [-x, x] entre video y audio
    ruido: float = 0.0  # desviación del ruido gaussiano sumado a video y audio
    apagar_rama_p: float = 0.0  # probabilidad de poner en cero video o audio en una ventana
    escala_ganancia: float = 0.0  # multiplica video/audio por U(1-x, 1) (detectores menos seguros)


@dataclass
class Modelo:
    tipo: str = "gru"  # gru | lstm | mlp (sin contexto temporal) | regla (sin aprendizaje)
    bidireccional: bool = True
    oculto: int = 128
    capas: int = 1
    dropout: float = 0.2
    entradas: tuple = ("video", "audio", "partitura")
    # Salida de desviación (E11):
    #   salida_dev: regresion (un número por tecla y paso; smooth L1) | intervalos (clasificación en
    #               intervalos de dev_paso_ms entre -dev_max_ms y +dev_max_ms; el valor es el promedio
    #               ponderado por las probabilidades)
    #   ancla_dev:  tocado (la desviación se mide en el inicio de la nota tocada, que la red tiene que
    #               ubicar) | partitura (se mide en el inicio escrito, que la red ve exacto en su entrada)
    salida_dev: str = "regresion"
    ancla_dev: str = "tocado"
    dev_max_ms: float = 400.0
    dev_paso_ms: float = 20.0


@dataclass
class Entrenamiento:
    epocas: int = 15
    lr: float = 1e-3
    batch: int = 32
    weight_decay: float = 1e-4
    pesos_clase: str = "raiz"  # ninguno | raiz | inversa
    tope_peso: float = 30.0
    gamma_focal: float = 0.0  # 0 = entropía cruzada normal; >0 = pérdida focal
    lam_dev: float = 1.0  # peso de la pérdida de desviación
    paciencia: int = 0  # 0 = sin parada temprana
    programador: str = "ninguno"  # ninguno | coseno
    recorte_grad: float = 1.0
    dispositivo: str = "auto"
    # Afinar (E27): partir de los pesos de una red ya entrenada (carpeta con modelo_*.pt, relativa a la carpeta de
    # resultados si no es absoluta; "{semilla}" se reemplaza por la semilla). "" = desde cero.
    inicializar: str = ""


@dataclass
class Evaluacion:
    tol_ms: float = 50.0  # desviación a partir de la cual se avisa al estudiante
    min_pasos_aviso: int = 1  # posprocesado: duración mínima de un tramo omitida/agregada para avisar
    tol_evento_pasos: int = 2  # tolerancia para emparejar avisos predichos y reales (2 pasos = 80 ms)
    usar_test: bool = False  # el test solo se mira al cierre de un hito
    sensibilidad: bool = True  # apagar cada rama en evaluación


@dataclass
class Config:
    nombre: str = "base"
    semilla: int = 7
    datos: Datos = field(default_factory=Datos)
    simulacion: Simulacion = field(default_factory=Simulacion)
    aumentos: Aumentos = field(default_factory=Aumentos)
    modelo: Modelo = field(default_factory=Modelo)
    entrenamiento: Entrenamiento = field(default_factory=Entrenamiento)
    evaluacion: Evaluacion = field(default_factory=Evaluacion)

    def a_dict(self) -> dict:
        return _normalizar(asdict(self))

    def huella(self) -> str:
        """Hash corto de la configuración (sin el nombre), para reconocer corridas repetidas."""
        d = self.a_dict()
        d.pop("nombre", None)
        if not d["entrenamiento"].get("inicializar"):
            d["entrenamiento"].pop("inicializar", None)  # así las corridas anteriores a E27 conservan su huella
        return hashlib.sha1(json.dumps(d, sort_keys=True).encode()).hexdigest()[:10]


def _normalizar(x):
    if isinstance(x, (list, tuple)):
        return [_normalizar(v) for v in x]
    if isinstance(x, dict):
        return {k: _normalizar(v) for k, v in x.items()}
    return x


def _construir(cls, valores: dict, ruta: str = ""):
    validos = {f.name: f for f in fields(cls)}
    desconocidas = set(valores) - set(validos)
    if desconocidas:
        raise KeyError(f"Claves desconocidas en '{ruta or 'raíz'}': {sorted(desconocidas)}")
    obj = cls()
    for k, v in valores.items():
        actual = getattr(obj, k)
        if is_dataclass(actual):
            v = _construir(type(actual), v or {}, f"{ruta}.{k}".strip("."))
        elif isinstance(actual, tuple) and isinstance(v, list):
            v = tuple(v)
        elif isinstance(actual, float) and isinstance(v, (int, str)) and not isinstance(v, bool):
            v = float(v)  # YAML lee "1e-3" como texto
        setattr(obj, k, v)
    return obj


def desde_dict(d: dict) -> Config:
    return _construir(Config, copy.deepcopy(d))


def aplicar_cambios(d: dict, cambios: dict) -> dict:
    """Aplica cambios con claves con puntos: {'modelo.oculto': 256} -> d['modelo']['oculto'] = 256."""
    d = copy.deepcopy(d)
    for clave, valor in cambios.items():
        partes = clave.split(".")
        nodo = d
        for p in partes[:-1]:
            nodo = nodo.setdefault(p, {})
        nodo[partes[-1]] = valor
    return d


def leer_yaml(ruta: str | Path) -> dict:
    with open(ruta, encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def cargar(ruta: str | Path, cambios: dict | None = None) -> Config:
    return desde_dict(aplicar_cambios(leer_yaml(ruta), cambios or {}))
