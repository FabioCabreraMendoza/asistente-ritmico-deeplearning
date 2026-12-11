# Asistente de ritmo para piano con Deep Learning

[![Abrir en Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/FabioCabreraMendoza/asistente-ritmico-deeplearning/blob/main/notebooks/Asistente_ritmo.ipynb)
[![ci](https://github.com/FabioCabreraMendoza/asistente-ritmico-deeplearning/actions/workflows/ci.yml/badge.svg)](https://github.com/FabioCabreraMendoza/asistente-ritmico-deeplearning/actions/workflows/ci.yml)

Los estudiantes de piano que practican sin profesor pierden el pulso. Este asistente **mira el teclado** con una
cámara, **escucha** con un micrófono y tiene delante **la partitura** del ejercicio. Al terminar cada frase le dice al
estudiante qué tecla falló, en qué compás y por cuántos milisegundos:

```
Compás 5:
  - tiempo 2 · Re4: 120 ms tarde
  - tiempo 3 · Si3: no se tocó
  - tiempo 3 · Do4: se tocó pero no está en la partitura
```

Proyecto del curso de **Deep Learning**, Ingeniería de Sistemas e IA, Universidad Privada Antenor Orrego (UPAO).
Docente: Mg. Walter Leturia.

## Resultado final

En las 9 grabaciones de test de PianoVAM, con la cámara y el micrófono procesados por los detectores reales:

| | F1 de los avisos | Error en notas desviadas |
|---|---|---|
| Regla sin aprendizaje (línea base) | 0.489 | 54.5 ms |
| Nuestra red, entrenada con detectores simulados (E20) | 0.882 | |
| **Nuestra red afinada con salidas reales (E27)** | **0.902** (precisión 0.90, recall 0.90) | **43 ms** |

Los detectores rinden lo que publicaron sus autores: V2N 0.918 (publicado 0.909) y la CRNN 0.969 (publicado 0.967).
Detalle en [`docs/resultados/E27_test.md`](docs/resultados/E27_test.md).

## Cómo funciona

![Arquitectura del asistente](docs/arquitectura.png)

1. **Un reloj común.** El metrónomo marca el 0 s y todo se lleva a pasos de 40 ms (25 por segundo).
2. **Tres entradas de 88 valores por paso** (una por tecla):
   - video → **V2N** (Kim et al., ISMIR 2026), congelado: qué teclas están apretadas;
   - audio → **CRNN de ByteDance** (Kong et al., 2021), congelada: cuándo empieza cada nota;
   - partitura (MIDI + BPM) → **piano-roll**, sin modelo.
3. **Ventanas de 2 s** (50 pasos × 264 valores) cada 1 s.
4. **Nuestra red** (1.08 M parámetros): LayerNorm → Linear(264→256) → ReLU → Dropout → **GRU bidireccional** de 256
   → dos cabezas por tecla y paso: **estado** (sin nota, correcta, omitida, agregada) y **desviación** en ms. Es
   discriminativa: clasifica y mide, no genera música. Pérdida: entropía cruzada con pesos por clase + smooth L1.
5. **Posprocesado y reporte.** La red y una regla se combinan (ms promediados, notas muy corridas reubicadas, cada
   golpe de audio explica una sola nota) y cada segundo se pasa a compás y tiempo con `pulso = t × BPM / 60`.

**Transfer learning en dos etapas:** (1) V2N y la CRNN congelados como extractores de características; solo se
entrena nuestra red. (2) Nuestra red se **afina** con las salidas reales de los detectores (lr 1e-4), lo que gana a
entrenarla desde cero (E27).

## Datos

| Dataset | Qué se usa | Licencia |
|---|---|---|
| [PianoVAM](https://huggingface.co/datasets/PianoVAM/PianoVAM_v1) | 107 grabaciones con video, audio y MIDI; splits por grabación | CC BY-NC 4.0 |
| [MAESTRO v3](https://magenta.tensorflow.org/datasets/maestro) | solo el MIDI, como interpretaciones reales extra (su audio no: la CRNN se entrenó con él) | CC BY-NC-SA 4.0 |
| [Mutopia](https://www.mutopiaproject.org/) | 86 partituras pedagógicas (Burgmüller, Czerny, Clementi, Schumann, Anna Magdalena) | dominio público o CC BY-SA |

Los errores del estudiante son **simulados** a partir de interpretaciones reales, para tener etiquetas exactas. Los
datos, las grabaciones y los pesos no se suben al repositorio.

## Cómo usarlo

### En Colab (recomendado)

Abre [`notebooks/Asistente_ritmo.ipynb`](notebooks/Asistente_ritmo.ipynb) con el botón de arriba. Está ordenado en
partes: **0** preparación, **1** el asistente en acción (reporte y demo con nuestro piano), **2** resultado final con
detectores reales, **3** la bitácora de experimentos y **4** guardar resultados.

### En una computadora

```bash
pip install -e ".[entrenamiento,dev]"
pytest -q                                                   # pruebas en CPU, sin datos
python -m asistente.experimento configs/recomendado.yaml    # entrenar una red
python -m asistente.resumen <experimento>                   # tabla de resultados
python scripts/diagrama_arquitectura.py                     # regenerar docs/arquitectura.png
```

### Las demos

- **En vivo** (`scripts/demo_vivo.py`; en Windows, doble clic en `scripts\demo_vivo.bat`): metrónomo, teclado por
  USB-MIDI y una ventana con los avisos mientras se toca.
- **Grabada** (`scripts/demo_propia.py`, parte 1.2 del cuaderno): video del teléfono + MIDI del teclado; deja un
  reporte y un clip con los avisos sobre las teclas.

Guía completa en [`docs/DEMO.md`](docs/DEMO.md).

## Estructura del repositorio

```
src/asistente/      código: partitura, datos, modelo, entrenamiento, métricas, reporte, detectores, demo
configs/            un YAML por experimento (E00 a E27), con su pregunta e hipótesis
notebooks/          Asistente_ritmo.ipynb (Colab) y Prototipo_inicial.ipynb (el primer diseño, explicado)
scripts/            demos, descarga de partituras, verificación de detectores, diagrama
tests/              pruebas con pytest (CPU, sin datos)
docs/               EXPERIMENTOS.md (bitácora), DEMO.md, arquitectura.png, resultados/ (tablas)
registro/           experimentos.csv: una fila por corrida (commit, configuración y métricas)
```

## Documentación

- [`docs/EXPERIMENTOS.md`](docs/EXPERIMENTOS.md): la bitácora, del E00 al E27, con pregunta, resultado y conclusión.
- [`docs/ETICA_E_IMPACTO.md`](docs/ETICA_E_IMPACTO.md): sesgos y equidad, privacidad y leyes, salud, cultura, desarrollo
  sostenible y uso de recursos, con sus mitigaciones.
- [`docs/resultados/`](docs/resultados): la tabla de cada experimento.
- [`docs/ejemplo_reporte.md`](docs/ejemplo_reporte.md): un reporte completo para el estudiante.
- [`docs/MODELOS.md`](docs/MODELOS.md): por qué V2N y la CRNN, los modelos descartados y la estrategia de transfer learning.

## Rúbrica del curso: dónde está cada evidencia

| Criterio | Evidencia |
|---|---|
| **Selecciona, adapta e implementa** arquitecturas profundas | Modelos del dominio piano elegidos y descartados con razones ([`docs/MODELOS.md`](docs/MODELOS.md)). V2N (CNN + BiLSTM) y la CRNN (CNN + biGRU) congelados, más nuestra GRU bidireccional ([`src/asistente/modelo.py`](src/asistente/modelo.py), [`docs/arquitectura.png`](docs/arquitectura.png)). |
| **Optimiza el rendimiento** | GRU causal contra bidireccional (E02), hiperparámetros (E03), pérdida (E04), datos (E15-E18), afinar contra desde cero (E27): de 0.489 (regla) a 0.902 de avisos en test ([`docs/EXPERIMENTOS.md`](docs/EXPERIMENTOS.md)). |
| **Estándares éticos:** sesgos, equidad, recursos | Sesgo adulto → niño medido (E05: 0.714 → 0.544) y mitigado con datos mixtos (0.600); brecha por cámara (0.918 → 0.47); 1.08 M parámetros entrenados contra 48 M reutilizados ([`docs/ETICA_E_IMPACTO.md`](docs/ETICA_E_IMPACTO.md), secciones 1 y 4). |
| **Impacto social, legal y ético** con mitigación | Video de menores y Ley 29733, licencias no comerciales, avisos falsos y bienestar, repertorio y cultura, ODS 4 y 10 ([`docs/ETICA_E_IMPACTO.md`](docs/ETICA_E_IMPACTO.md), secciones 2 a 4). |
| **Frameworks de Deep Learning** para construir, entrenar y validar | PyTorch ([`src/asistente/`](src/asistente)); entrenamiento en Colab con GPU T4 ([`notebooks/Asistente_ritmo.ipynb`](notebooks/Asistente_ritmo.ipynb)). |
| **Limitaciones y rendimiento** de las herramientas | V2N y la CRNN medidos contra lo publicado (0.918 y 0.969; [`docs/resultados/detectores_test.md`](docs/resultados/detectores_test.md)); V2N con otra cámara (0.47); la CRNN no es causal ([`docs/DEMO.md`](docs/DEMO.md)). |
| **Ajuste de hiperparámetros** | Tamaño de la GRU (64, 128, 256) por tasa de aprendizaje (3e-4, 1e-3): gana 256 con 1e-3, 0.784 de F1 macro ([`docs/resultados/E03_hiperparametros.md`](docs/resultados/E03_hiperparametros.md)); pesos de clase de la pérdida: sin ellos la red colapsa a decir "sin nota" (0.344 contra 0.714, E04). |
| **Experimentación reproducible** | Un YAML por experimento, semilla fija, 3 semillas por resultado, splits por grabación, test una sola vez y un registro con commit, versión de torch y GPU ([`registro/experimentos.csv`](registro/experimentos.csv)); 91 pruebas y CI en GitHub. |

## Límites

- Datos de **adultos**, no de niños, y errores simulados (más limpios que los de un niño).
- Supone que se toca **de corrido y a tempo fijo**; si el estudiante repite o salta compases, se desfasa.
- **No es instantáneo:** la red bidireccional necesita la frase completa (el aviso llega 1.5 a 2.5 s después).
- V2N pierde mucho con otra cámara y otro piano: en nuestra prueba con un teléfono en mano bajó de 0.918 a 0.47
  (aun así, el asistente encontró los 8 errores reales de la toma).

## Equipo

Cabrera Mendoza Fabio Alejandro · Bazauri Villanueva Angel Sebastian · Salinas Rojas Joseph Kevin ·
Asuncion Chira Luis Gerardo · Baldeón Julca Rodrigo

## Créditos y licencias

- **V2N:** Kim, Sohn, Nam y Lerch, *Multi-Task Multi-Frame Visual Piano Transcription*, ISMIR 2026
  ([código](https://github.com/yonghyunk1m/V2N), MIT; pesos CC BY 4.0).
- **CRNN de ByteDance:** Kong et al., *High-resolution Piano Transcription with Pedals by Regressing Onset and Offset
  Times*, 2021 ([código](https://github.com/bytedance/piano_transcription)). Revisar su licencia antes de
  redistribuir los pesos.
- **PianoVAM** (CC BY-NC 4.0) y **MAESTRO** (CC BY-NC-SA 4.0): uso no comercial.
