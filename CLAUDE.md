# Contexto del proyecto: Asistente de ritmo para piano con Deep Learning

Documento para que Claude Code (y el equipo) entienda el proyecto y la investigación detrás. Escrito el 28 de noviembre de 2026; secciones 9, 10, 11, 12.2 y 14 actualizadas el 29 de noviembre de 2026 al pasar el código a `src/`.

## 1. Qué es el proyecto

- **Curso:** Deep Learning, Universidad Privada Antenor Orrego (UPAO), Ingeniería de Sistemas e IA. Docente: Mg. Walter Leturia.
- **Equipo:** Cabrera Mendoza Fabio Alejandro, Bazauri Villanueva Angel Sebastian, Salinas Rojas Joseph Kevin, Asuncion Chira Luis Gerardo, Baldeón Julca Rodrigo.
- **Problema:** estudiantes de piano (niños en clase) practican sin docente y les cuesta mantener el pulso y la precisión rítmica. El asistente compara lo que toca el estudiante con la partitura del ejercicio y le muestra qué tecla falló, en qué compás y cuánto se desvió.
- **Restricción práctica:** no habrá videos de estudiantes (no hay permisos). Los datos son externos: partituras reales de iniciación (Mutopia), interpretaciones reales de PianoVAM y MAESTRO (adultos), con estudiante, errores y detectores simulados.
- **Idioma de trabajo:** español. Responder y comentar el código en español.

## 2. Retroalimentación del profesor (decisiones obligatorias)

Del 14 de octubre:
1. Considerar **video** como entrada para omitir el primer preprocesamiento de audio.
2. La **entrada de la red debe incluir lo que se toca y lo que debería tocarse** (la partitura). No basta con decir "se adelantó / no se adelantó".
3. La red **no debe ser generativa**; debe ser discriminativa.
4. Elegir qué modelo conviene al proyecto, con justificación técnica.

Control de avance pedía: problema, datasets (no vale usar solo 1), tipo de red, si habrá transfer learning o fine-tuning, entrada, salida y entrenamiento preliminar.

## 3. Restricciones de la tarea de transfer learning (11 de noviembre)

- Buscar **2 modelos** aplicables a transfer learning, describiendo arquitectura, dominio, dataset de entrenamiento y otros.
- **No usar modelos populares/genéricos.** Basarse en literatura blanca y estado del arte.
- Solo modelos **dentro del dominio** del proyecto (piano), no demasiado amplios.
- Se permiten modelos parciales ("frankenstein", cortar un modelo), pero como **última opción**.
- **No usar transformers** (no se han visto en clase). **GRU/LSTM sí** (se vio la GRU el 11 de noviembre), así que una CRNN es aceptable.
- Es una tarea teórica; la justificación puede ser técnica. La defensa fue de 5 minutos.

## 4. Diseño actual

Reloj común: el metrónomo marca 0 s. Todo se lleva a una rejilla de **40 ms (25 fps)**. Ventana de **50 pasos = 2 s**, paso entre ventanas de 1 s.

| Entrada por paso | Fuente | Valores |
|---|---|---|
| Video del teclado | V2N congelado, salida "key hold" | 88 |
| Audio | CRNN de ByteDance congelada, salida de inicio de nota (`reg_onset_output`), 100 pasos/s reducidos a 25 con máximo de cada 4 | 88 |
| Partitura | piano-roll del ejercicio (de MIDI o MusicXML + BPM), entra directo a la GRU, sin modelo preentrenado | 88 |

Entrada total por ventana: **50 × 264**. Red nueva: LayerNorm, Linear(264→128), ReLU, **GRU bidireccional**, y dos cabezas:
- **Salida 1:** estado por tecla y paso, `(50, 88, 4)`: sin nota, correcta, omitida, agregada.
- **Salida 2:** desviación en ms por tecla y paso, `(50, 88)` (en el código en unidades de 100 ms; positivo = tarde).

Cómo se ubica el error en la partitura: el segundo del error se convierte en tiempo musical con el tempo (`pulso = t × BPM / 60`) y de ahí a compás y tiempo. Asume tempo fijo y que el estudiante toca de corrido; si se salta o repite compases, la correspondencia se desfasa (mejora futura: alineación tipo DTW).

Causalidad: la biGRU **no es causal** (usa pasado y futuro de la ventana). Por eso la retroalimentación llega al terminar cada ventana, no nota por nota en vivo.

## 5. Estrategia de transfer learning

1. **Feature extraction:** V2N y CRNN congelados; sus salidas se guardan en disco; solo se entrena la GRU nueva y las cabezas (lr alta, p. ej. 1e-3). Usar probabilidades sin umbral.
2. **Fine-tuning:** descongelar las últimas capas de cada detector con lr mucho menor (p. ej. 1e-5). Valores de partida, a afinar. Exige pasar video y audio por los modelos en cada paso de entrenamiento (no con características guardadas).
3. Comparar contra un modelo entrenado desde cero. Evaluar con F1 por clase y MAE en ms, dividiendo **por grabación** (no por ventana). Usar los splits de PianoVAM.

## 6. Modelos elegidos (investigación)

### V2N (video)
- **Paper:** "Multi-Task Multi-Frame Visual Piano Transcription", Kim, Sohn, Nam, Lerch, ISMIR 2026, arXiv 2608.03419.
- **Código:** https://github.com/yonghyunk1m/V2N (según el paper; checkpoints en el repo). Peso citado: `v2n_pianovam.safetensors` en la release v0.1. Licencias: código MIT, pesos CC BY 4.0.
- **Arquitectura:** ResNet-18 en gris, entrenado desde cero, sobre ventanas de 5 fotogramas (extractor tipo S2S), más 3 bloques convolucionales tomados de Conformer **sin autoatención**, más 4 cabezas BiLSTM(256). ~28.2M parámetros.
- **Entrada:** video recortado por transformación de perspectiva al teclado, **800×144, gris, 25 fps**; segmentos de 1 s con paso de 0.5 s, conservando la parte central de cada predicción.
- **Salidas:** onset, offset y key hold por tecla (88) y velocity. Para este proyecto se usa **key hold**.
- **Dataset:** PianoVAM. F1 de onset 94.7% (50 ms) / 97.0% (100 ms); frame 90.9%. La transferencia PianoVAM↔R3 cae mucho (riesgo de generalización).
- **Preprocesamiento:** PianoVAM trae esquinas anotadas del teclado; hace falta el warp de perspectiva.

### CRNN de ByteDance (audio)
- **Paper:** Kong et al., "High-resolution Piano Transcription with Pedals by Regressing Onset and Offset Times", arXiv 2010.01815 (2021).
- **Código/pesos:** paquete PyPI `piano_transcription_inference` (`PianoTranscription(device, checkpoint_path=None)`, `transcribe(audio, midi_path)`); checkpoint desde Zenodo (record 4034264). Repo de entrenamiento: github.com/bytedance/piano_transcription.
- **Arquitectura:** 4 submódulos (velocity, onset, frame, offset); cada uno con 4 bloques convolucionales (48/64/96/128 canales, pooling solo en frecuencia), FC 768 y 2 biGRU(256), 88 sigmoides. ~20.2M parámetros. **No causal.**
- **Entrada:** audio 16 kHz, log-mel 229 bins, hop 10 ms, segmentos de 10 s.
- **Dataset:** MAESTRO v2.0.0. F1 de onset 96.72%. Resolución temporal de 10 ms (contra 40 ms del video).
- **Verificar en Colab:** que `transcribe(...)["output_dict"]` tenga la clave `reg_onset_output` (el notebook imprime las claves).

### Rama de partitura
La partitura es simbólica y ya es una señal limpia: la opción por defecto es **entrenarla desde cero** dentro de la GRU. Opción de último recurso (frankenstein): el **encoder de PianoTree VAE** (Wang et al., ISMIR 2020, arXiv 2008.07118; GRU bidireccional jerárquica; 5K piezas de Musicalion y POP909, 19.8K segmentos de 8 tiempos; embeddings de 512 por instante; código MIT en github.com/ZZWaang/PianoTree-VAE, **no se confirmó que haya pesos**). Problemas: es un VAE (generativo; solo se usaría el encoder), trabaja con segmentos de 8 tiempos y repertorio adulto.

### Modelos descartados y por qué
- **Video2Roll Net (Audeo):** ResNet18 + autoatención; F1 56.4%; entrenado con un solo pianista; pesos en Drive sin licencia.
- **hFT-Transformer, ViT visual:** transformers.
- **Sight to Sound:** sin implementación oficial; reimplementación de tesis generaliza mal (F1 28.04).
- **Onsets and Frames:** código obsoleto (TF 1.15).
- **MidiBERT-Piano:** 111M parámetros, BERT (transformer).
- **Transkun:** transformer + semi-CRF, salida MIDI.
- **PianoVAM filtro visual:** usa MediaPipe Hands (no es el detector de teclas).
- **Agrawal & Dixon 2020 (Siamese CNN audio-partitura):** la partitura se sintetiza a audio; sin código/pesos confirmados.
- **Dorfer et al. 2018:** usa imagen de partitura; sin enlace al modelo.

## 7. Datos: PianoVAM

- Hugging Face: `PianoVAM/PianoVAM_v1`. 107 grabaciones, video 1080p 60 fps, audio WAV 44.1 kHz, MIDI, TSV (`onset, key_offset, frame_offset, note, velocity`), Handskeleton (MediaPipe), Fingering. ~45 GB. **Licencia CC BY-NC 4.0** (no comercial).
- Carpetas: `Audio/`, `Video/`, `MIDI/`, `TSV/`, `Handskeleton/`, `Fingering/`, `Fingering_GT/`, `metadata.json`. El nombre de grabación es `YYYY-MM-DD_HH-MM-SS` (confirmado en las 107).
- `metadata.json` define los splits: train 53, valid 9, test 9, ext-train 28, special(blurry) 7, special(4hands) 1. **Verificado:** dict por índice; campos `record_time` (nombre de la grabación), `split`, `P1_skill` (Beginner 10, Intermediate 27, Advanced 70), `P1_age` y esquinas `Point_LT/RT/RB/LB` como texto `"x, y"`.
- Dominio: adultos, no niños; el cambio de dominio es un riesgo declarado.

## 8. El notebook original (`notebooks/Prototipo_inicial.ipynb`, antes `Asistente_ritmo_piano.ipynb`)

Secciones: 1 instalación; 2 configuración (`MODO = "demo"` o `"pianovam"`, constantes de rejilla); 3 partitura como piano-roll y **simulación de errores**; 4 datos sintéticos; 5 extracción de características (audio, video, caché en Drive); 6 dataset de ventanas; 7 modelo `AsistenteRitmo`; 8 entrenamiento etapa 1; 9 evaluación y sensibilidad por rama; 10 reporte de errores con compás y tiempo; 11 fine-tuning (explicado, sin código); 12 pendientes.

Decisiones de diseño que no son obvias:
- **Errores simulados:** la partitura se fabrica alterando lo que realmente se tocó (agregada = se quita de la partitura; omitida = nota extra en la partitura; desviada = la partitura desplaza la nota 60–300 ms). Así las etiquetas son exactas. Se vuelven a sortear cada época. Limitación: más limpio que los errores de un niño real.
- **Etiquetas de estado a lo largo de toda la duración de la nota.** Con solo el instante de inicio, ~99.9% de las celdas eran "sin nota" y la red habría colapsado. La desviación en ms sí se mide solo en el inicio (con máscara).
- **Pérdida:** entropía cruzada ponderada (pesos ~ raíz de la razón de frecuencias, tope 30) + smooth L1 de la desviación enmascarada.
- **Audio a 40 ms:** máximo de cada 4 pasos para no perder inicios de nota.
- **Video a 25 fps:** se leen frames con `grab()` y se escogen por índice `round(k·fps/25)`.
- **Sensibilidad por rama:** se pone en cero una rama en la prueba (no es un reentrenamiento).

## 9. Estado y qué probé

- **El código vive en `src/asistente/`** (el notebook original queda como referencia explicada en `notebooks/Prototipo_inicial.ipynb`; `notebooks/Asistente_ritmo.ipynb`, antes `Experimentos_colab.ipynb`, es el notebook delgado que orquesta, ordenado en partes: 0 preparación, 1 el asistente en acción, 2 resultado final con detectores reales, 3 bitácora E17-E25, 4 guardar resultados).
- **Probado y ejecutado (CPU, torch 2.15):** modelo, pérdida, entrenamiento etapa 1, evaluación por grabación completa, reporte con compás y tiempo, barridos y registro. 31 pruebas con `pytest` (numpy + torch CPU).
- **Detectores simulados calibrados:** en perfil adulto el simulador da F1 de frame de video ~0.907 (V2N publicado: 0.909) y F1 de onset de audio ~0.972 (CRNN publicada: 0.967). El simulador del notebook (`detector: simple`) daba 1.000 en ambos, y con él cualquier método parece perfecto.
- **Modo metrónomo (base desde E01):** en clase se toca con metrónomo y la partitura trae BPM y compás; la simulación parte de la partitura y simula al estudiante (`simulacion.modo: desde_partitura`). PianoVAM sigue en `desde_tocado`. Ver D5 en `docs/EXPERIMENTOS.md`.
- **Experimentos E00-E10 hechos (datos sintéticos y notas reales de PianoVAM con detectores simulados):** conclusiones y síntesis en `docs/EXPERIMENTOS.md`. Configuración de partida: `configs/recomendado.yaml` (GRU bi de 256 unidades, lr 1e-3, 80 épocas, pesos de raíz, aumento de desfase, entrenamiento mixto). La GRU del notebook (128 unidades, 15 épocas) no superaba a una regla sin aprendizaje; la recomendada sí, sobre todo en el perfil niño.
- **E11 (rama `feature/modelo-gru`):** la desviación se ancla en el inicio escrito (`modelo.ancla_dev: partitura`), y la mejor combinación es un **híbrido**: la red decide el estado de cada nota y la regla mide los ms en el inicio escrito. F1 macro 0.834, F1 de avisos 0.722, 32 ms (E10: 0.787 / 0.458 / 83 ms). Opción `modelo.salida_dev: intervalos` disponible, pero no recomendada.
- **E12 (perfil niño) y E13 (PianoVAM):** el híbrido es el mejor en avisos y en ms en los dos (niño: 0.554 / 39 ms; PianoVAM: 0.476 / 66 ms). En PianoVAM, la red con ancla tocada (256 unidades, 80 épocas) supera a la regla en F1 macro (0.638 contra 0.602), pero el ancla en la partitura la empeora (notas cortas y densas). **Híbrido B** (estado de la red con ancla tocada + ms de la regla): el mejor en PianoVAM (F1 0.638, avisos 0.512, 66 ms). En los ejercicios con metrónomo sigue ganando el **híbrido A** (ancla en la partitura), que es el recomendado para el dominio de destino. *Superado en PianoVAM por E20 (con 96 grabaciones o más).*
- **Reporte para el estudiante:** `reporte.reporte_hibrido` + `texto_reporte` (resumen y avisos por compás). Desde E21, los ms son el **promedio** de la red y la regla (`dev_red=` con los ms de la red; `ms="regla"` para el híbrido anterior); ayuda con redes bien entrenadas (112 tramos), no con una de 24. Demo: `docs/ejemplo_reporte.md`, con la red de 112 tramos de E19 (`python scripts/demo_reporte.py --modelo <carpeta con los pesos>`; celda en el cuaderno): precisión 0.77 y F1 0.66 en un tramo de Schumann (con la red de 24: 0.66 y 0.60). Lo que se escapa son desviaciones chicas (≤100 ms); notas desviadas ≥270 ms salen como "no se tocó"; notas repetidas de la misma tecla se confunden. Por defecto, un aviso como mucho por nota escrita (E14: precisión 0.60 → 0.82 en adulto, 0.47 → 0.70 en niño).
- **Datasets adicionales (1/12):** **Mutopia** (86 MIDI pedagógicos: Burgmüller, Czerny, Schumann Op. 68, Anna Magdalena, Clementi, Kuhlau; dominio público o CC BY-SA), con `scripts/descargar_partituras.py` → `datos/partituras/`, fuente `partituras`. E15: entrenar con partituras reales sube el F1 en obras reales de 0.641 a 0.765. **MAESTRO v3** (solo MIDI, CC BY-NC-SA 4.0) → `datos/maestro/`, fuente `maestro_midi` (combinable: `pianovam_midi+maestro_midi`). E16: rinde igual que PianoVAM para entrenar; sumarlo equivale a tener más PianoVAM. Nunca usar su audio (la CRNN se entrenó con él). `datos/` no se sube al repositorio.
- **Escala (E17, E18), confirmada en Colab con GPU (T4, 3 semillas; coincide con CPU):** con los 112 tramos de partituras, F1 macro 0.817 (24 tramos: 0.764; casi se aplana) y la red mide los ms mejor que la regla (49 contra 62 ms). PianoVAM + MAESTRO con 96 grabaciones: 0.780 en PianoVAM (12: 0.702; sigue subiendo parejo), y la red con ancla tocada parecía empatar con la regla en ms (67 contra 66). **Corregido (1/12):** ese error se lee en el inicio tocado real, que en uso nadie le da a la red; ubicándolo ella misma mide mucho peor (control de E20: 152 contra 66 ms con 12 grabaciones; `scripts/diagnostico_reanclado.py`). En PianoVAM, la red sola justa es la de ancla en la partitura (E20).
- **E19 y E20 (2/12, Colab, 3 semillas; red sola contra híbrido medidos igual, avisos por nota):** en partituras gana el **híbrido A** por poco (0.649 contra 0.638): la red mide mejor las notas desviadas (49 contra 62 ms) pero inventa más desviaciones (precisión 0.67 contra 0.73). En PianoVAM + MAESTRO, con 96 grabaciones o más el **ancla en la partitura** supera a la tocada (al revés que E13), y con 192 la **red sola** es la mejor: 0.754 de avisos contra 0.738 del híbrido A y 0.700 del B, con 66 ms (igual que la regla). El F1 macro elegía el ancla tocada: para entregar, mirar los avisos. Las corridas repiten E17 y E18 exactamente en la misma GPU.
- **E21 (2/12, reevaluación sin reentrenar de las redes de E19 y E20, `python -m asistente.reevaluar`):** con el mismo estado de la red, **promediar los ms de la red y de la regla** (`combinar_ms(..., "promedio")`) es lo más estable: mejor en partituras (0.656 de avisos contra 0.649 del híbrido, 49 ms) y en PianoVAM con 96 grabaciones (0.741), empata con la red sola con 192 (0.752 contra 0.755), y supera al híbrido en las 9 combinaciones de dominio y semilla. `confirmada` (avisar solo si red y regla coinciden) sube la precisión pero pierde demasiado recall. Elegido en valid: confirmar en test.
- **E23 (2/12, reevaluación):** emparejar uno a uno las notas repetidas de la misma tecla (variante `perdedoras`) sube los avisos a **0.684** en partituras y **0.839** en PianoVAM con 96 grabaciones (0.844 con 192). Sin reentrenar, E21 a E23 llevan los avisos de 0.649 a 0.684 en partituras y de 0.731 a 0.839 en PianoVAM.
- **E25 (2/12, test, cierre del hito):** avisos por nota en test con la configuración final del reporte: **0.662** en partituras (regla sola 0.436, híbrido 0.624, red sola 0.629) y **0.913** en PianoVAM con 9 grabaciones de test (regla 0.431, híbrido 0.794, red 0.805); ms en notas desviadas 71 → 54 (partituras) y 51 → 40 (PianoVAM). Precisión / recall: 0.74 / 0.60 y 0.91 / 0.92. Lo más débil en partituras: avisos de tiempo chicos (tarde 0.585). Detalle en `docs/EXPERIMENTOS.md` (E25).
- **E24 (2/12, reevaluación):** avisos "de más" decididos con el golpe de audio emparejado (`agregadas="emparejado"`, por defecto): "de más" en PianoVAM 0.686 → 0.785. Sin reentrenar, E21 a E24 llevan los avisos de **0.649 a 0.685** en partituras y de **0.731 a 0.861** en PianoVAM con 96 grabaciones (0.870 con `golpe_libre`, mejor solo en PianoVAM).
- **E22 (2/12, reevaluación):** reubicar las notas muy desviadas (variante amplia) sube los avisos por nota a **0.680** en partituras y **0.811** en PianoVAM con 96 grabaciones (0.816 con 192), con más precisión y más recall. El reporte la usa por defecto.
- **Verificado con PianoVAM real (29/11):** estructura de `metadata.json` (D6 en `docs/EXPERIMENTOS.md`) y fuente `pianovam_midi` con MIDI reales. Se corrigió la conversión de las esquinas del teclado (venían como texto).
- **Detectores reales (2/12):** `DetectorVideo` (V2N) **completo y verificado**: pesos de la release v0.1 cargan con strict=True (28.2 M), mismo preprocesamiento que V2N (cuadros y ensamblado idénticos a sus funciones), F1 de *key hold* 0.951 contra el MIDI real en 40 s de una grabación de test (0.988 de acuerdo con las predicciones publicadas por los autores). Rutas por variables de entorno `V2N_REPO` y `V2N_PESOS`. Clave `reg_onset_output` de la CRNN confirmada en su código fuente (no corrida aquí: Zenodo no es accesible desde este entorno). `scripts/verificar_detectores.py` y E26 listos para Colab con GPU.
- **Detectores reales en test (2/12, Colab):** V2N 0.918 de F1 de *key hold* (publicado 0.909) y CRNN 0.969 de F1 de inicios (publicado 0.967) en las 9 grabaciones de test; desfase audio-video 0 ms en 8 de 9 (`docs/resultados/detectores_test.md`). **E26:** las redes de E20 sin reentrenar, con detectores reales: avisos **0.824** (final) y **0.880** (`golpe_libre`, la recomendada para PianoVAM), contra regla 0.489 e híbrido 0.654; la caída frente a lo simulado (0.913) viene de "de más" (video real con tramos sin golpe de audio). La red se resiente (F1 macro 0.854 → 0.668): siguiente, **E27** (afinar con salidas reales).
- **E27 hecho en valid (6/12, Colab, 3 semillas):** afinar nuestra red con salidas reales (`entrenamiento.inicializar`, `configs/E27_afinar_reales.yaml`, lr 1e-4 desde la red de E20 con 192 grabaciones) gana en las 3 semillas: en valid real, F1 macro 0.605 → **0.798**, red sola 0.605 → 0.730, avisos final 0.781 → 0.847 y `golpe_libre` 0.839 → **0.860**; "de más" 0.616 → 0.773. Desde cero con 24 grabaciones reales queda debajo (0.756) y sumar MAESTRO simulado no ayuda (0.791). V2N y la CRNN quedan congelados: ya rinden lo publicado, afinarlos no se justifica.
- **E27 en test (6/12, una sola vez, 9 grabaciones, detectores reales):** la afinada supera a la de E20 sin afinar en las 3 semillas: F1 macro 0.685 → **0.854**, red sola 0.651 → 0.785, avisos final 0.822 → 0.887 y `golpe_libre` 0.882 → **0.902** (precisión 0.90, recall 0.90), 43 ms en notas desviadas (regla sola: 0.489 y 54.5 ms). **Es el resultado final con detectores reales** (`docs/resultados/E27_test.md`). Test ya se usó: cambios posteriores se comparan en valid.
- **Demo con grabación propia (7/12, sin correr con datos reales todavía):** un integrante toca el Minueto en Sol (Mutopia `anna-magdalena-04`, está en el train de partituras) con metrónomo, webcam cenital y USB-MIDI. `scripts/demo_propia.py` (`cuadro`, `detectores`, `reporte`) y `src/asistente/demo.py`: alinea los tres relojes (video, MIDI del teclado y partitura) por correlación de inicios, saca los errores reales del MIDI (emparejamiento uno a uno por tecla) y deja reporte, figura y clip con los avisos. Celdas al final del cuaderno. **Probado aquí** con V2N real sobre un video de PianoVAM pasado a 720p y 30 fps (F1 de *key hold* 0.941; MIDI corrido 3.2 s, recuperado), audio y partitura simulados (la CRNN no corre en este entorno). Riesgo: V2N con otra cámara y otro piano.
- **Demo en vivo (7/12):** `scripts/demo_vivo.py` (metrónomo, MIDI del teclado por USB, ventana con los avisos; 2-3 s de retraso por la red bidireccional) y `demo.EnVivo` (ventana por ventana; entrega los mismos avisos que el reporte completo). Simplificación: el MIDI reemplaza a V2N y la CRNN. Red para esas entradas: `configs/demo_midi.yaml` (detector simple). En valid, la red gana en F1 macro (0.929 contra 0.778) pero **la regla con el posprocesado de E22-E24 gana en avisos (0.802 contra 0.770)**: con entradas perfectas basta la regla; la red hace falta con detectores reales (E27). La demo usa la regla por defecto. Guía: `docs/DEMO.md`.

## 10. Pendientes (en orden)

1. ~~Correr E17 a E20 en Colab con GPU~~ **hecho** (1/12 y 2/12, 3 semillas). Flujo: `notebooks/Asistente_ritmo.ipynb` deja el registro en Drive (`experimentos_colab.csv`) y se suma con `scripts/unir_registros.py`. La caché de Hugging Face va a `/content/hf` (en Drive los MIDI llegaban dañados). Columnas `valid_red_nota_*` contra `valid_hibrido_nota_*`; tabla con `python -m asistente.resumen E20_red_sola_pianovam --columnas red_vs_hibrido`. Los barridos de Colab guardan los pesos con `--guardar-modelo` (E19 y E20 sí; E17 y E18 no). E21 hecho (gana `promedio`, ya en el reporte). Demo del reporte rehecha con la red de 112 tramos (2/12). Siguiente: confirmarlo en test al cierre del hito. **E22 hecho (2/12):** nota muy desviada como "tarde"/"temprano" en vez de "no se tocó" (`metricas.reubicar_omitidas`). La variante **amplia** (basta que el audio encuentre la tecla cerca) gana en las 9 combinaciones: avisos 0.656 → 0.680 en partituras, 0.741 → 0.811 en PianoVAM 96 y 0.752 → 0.816 en 192; el reporte la usa por defecto. Demo rehecha con la amplia (el La4 tocado 273 ms antes pasa de "no se tocó" a "320 ms antes, muy desviada"; el Sol4 sigue igual, sin pico de audio). **E23 hecho (2/12):** notas repetidas de la misma tecla; cada golpe de audio explica una sola nota escrita (`metricas.regla_emparejada`, emparejamiento uno a uno por programación dinámica). Variante `perdedoras` (la nota sin golpe pierde sus ms prestados), por defecto en el reporte: mejora en las 9 combinaciones (partituras 0.680 → 0.684; PianoVAM 96 0.811 → 0.839, precisión 0.87 → 0.91). **E24 hecho (2/12):** avisos "de más" decididos con el audio (`metricas.golpes_emparejados`, `metricas.filtrar_agregadas`); el filtro por distancia de E14 borraba notas de más reales en PianoVAM. `emparejado` (por defecto en el reporte) mejora en las 9 combinaciones: partituras 0.684 → 0.685, PianoVAM 96 0.839 → 0.861 ("de más" 0.686 → 0.785). `golpe_libre` es mejor en PianoVAM (0.870) pero pierde en partituras. **E25 hecho (2/12, test, cierre del hito):** `configs/E25_test.yaml` (`split: test` en `asistente.reevaluar`). Se mantiene el orden regla < híbrido < red sola < final en todo; final gana al híbrido en las 9 combinaciones. Test ya se usó: cualquier cambio futuro de esta parte se compara en valid.
2. ~~Completar `DetectorVideo`~~ **hecho y verificado (2/12)** en `src/asistente/pianovam.py` (en `feature/modelo-gru`, no en `feature/adaptador-v2n`, por el plazo). E26 hecho. **E27 hecho (6/12)**: gana afinar; en test, avisos **0.902** con `golpe_libre` (E20 sin afinar: 0.882).
3. ~~Inspeccionar `metadata.json` y ajustar `split_y_esquinas`~~ **hecho** (D6). Las grabaciones Beginner solo están en ext-train y test.
4. ~~Confirmar `reg_onset_output`~~ (en su código fuente) y medir el **desfase audio/video**: lo mide `scripts/verificar_detectores.py` (`pianovam.desfase_av`); E06 mide cuánto importa.
5. Correr `fuente: pianovam_midi` (notas reales + detectores simulados) y luego `fuente: pianovam` con pocas grabaciones.
6. ~~Correr E01-E07~~ **hecho** (E00-E10). Siguientes: las propuestas de mejora al final de `docs/EXPERIMENTOS.md` (salida de desviación, rama de audio, PianoVAM completo).
7. ~~Decidir si se hace fine-tuning~~ **decidido (2/12):** los detectores quedan congelados (ya rinden lo publicado en PianoVAM; V2N se entrenó con su train). Se afina **nuestra red** con salidas reales (E27: gana a entrenarla desde cero).
8. Lectura de la partitura de cada ejercicio (MIDI o MusicXML + BPM) y alineación si el estudiante se salta compases.
9. ~~Grabaciones propias~~: no habrá permisos. En su lugar: partituras reales (Mutopia) y más interpretaciones reales (MAESTRO). Hecho en E17 y E18. Siguientes: (a) ~~comparar el híbrido con la red sola~~ hecho (E19, E20); (b) ~~escalar MAESTRO a 96 y 192~~ hecho (192: red sola 0.754 de avisos); (c) sumar más colecciones de Mutopia (obras nuevas).

## 11. Otros entregables ya hechos (en Claude, no en esta carpeta)

- Documento "Transfer learning para el asistente de ritmo en piano" (modelos, estrategia, riesgos, guion de 5 minutos).
- Documento "Guion de defensa: transfer learning en el asistente de ritmo".
- Faltan por actualizar al diseño actual: el informe `Primera_Unidad_DL.md` (aún describe el diseño anterior de solo audio), el diagrama `arquitectura.png` y el seguimiento de rúbrica.

## 12. Ramas y MLOps (Colab + GitHub)

Pensado para un equipo de 5 personas, GPU solo en Colab y sin servidores propios. **Creado:** las ramas de 12.1, la estructura de 12.2, el CI, `nbstripout` (pre-commit), la configuración por YAML y el registro CSV. **No creado:** protección de `main` (se hace en GitHub), Weights & Biases, DVC, etiquetas de versión.

### 12.1 Ramas

| Rama | Para qué | Reglas |
|---|---|---|
| `main` | Versión estable y demostrable. | Protegida. Solo entra código por Pull Request con CI en verde. Cada entrega se etiqueta (`v0.1-demo`, `v0.2-pianovam`, `v1.0-entrega`). |
| `develop` | Integración del trabajo del equipo. | Los Pull Requests de las ramas de trabajo apuntan aquí. Se fusiona a `main` cuando está probada. |
| `feature/adaptador-v2n` | Pendiente 2: cargar V2N y devolver key hold. | Un responsable. Se prueba con un video corto antes de fusionar. |
| `feature/metadata-pianovam` | Pendiente 3: splits y esquinas del teclado. | Incluye un script que imprime una entrada de `metadata.json`. |
| `feature/sincronizacion-av` | Pendiente 4: desfase audio/video y clave `reg_onset_output`. | Guarda el desfase medido en un archivo de configuración. |
| `feature/pipeline-pianovam` | Pendiente 5: extracción de características con caché. | No sube datos ni cachés al repositorio. |
| `feature/modelo-gru` | Modelo, pérdida y entrenamiento etapa 1. | Debe superar la línea base definida en 12.4. |
| `feature/finetuning` | Pendiente 6: etapa 2. | Solo si la etapa 1 deja margen de mejora. |
| `feature/lectura-partitura` | Pendiente 7: MIDI o MusicXML + BPM, alineación. | Pruebas con un ejercicio pequeño de ejemplo. |
| `exp/AAAA-MM-DD-idea` | Experimentos (tasas de aprendizaje, tamaño de la GRU, pesos de clase). | No se fusionan. Se conserva la rama y se registra el resultado (12.3). Si funciona, se rehace limpio en una `feature/`. |
| `docs/informe`, `fix/descripcion` | Informe del curso y correcciones puntuales. | Ramas cortas, se borran al fusionar. |

Convenciones: commits cortos en español con prefijo (`feat:`, `fix:`, `exp:`, `docs:`, `test:`); una rama por tarea; Pull Request con al menos una revisión de otro integrante.

### 12.2 Estructura del repositorio

```
src/asistente/        # lógica: config, partitura, sintetico, datos, modelo, entrenamiento, metricas, reporte,
                      #         linea_base, pianovam, registro, experimento (CLI), resumen (CLI)
configs/              # base.yaml + un YAML por experimento (E00..E07) con pregunta e hipótesis
notebooks/            # Asistente_ritmo.ipynb (Colab, solo orquesta, importa de src/) y Prototipo_inicial.ipynb
scripts/              # calibrar_detectores.py
tests/                # pytest en CPU y sin datos
registro/             # experimentos.csv: una fila por corrida (commit, configuración, métricas)
docs/                 # EXPERIMENTOS.md (bitácora) y resultados/ (tablas generadas)
.github/workflows/    # integración continua
CLAUDE.md             # este documento
```

El notebook se mantiene delgado: la lógica vive en `src/` para que se pueda probar, revisar en Pull Requests y reutilizar en Colab o en local.

### 12.3 Procesos MLOps que encajan con Colab + GitHub

1. **Notebooks limpios en Git.** Usar `nbstripout` (hook de pre-commit) para no subir salidas ni contadores de ejecución; así los diffs son legibles.
2. **Integración continua con GitHub Actions** (CPU, menos de 2 minutos): `ruff` para estilo, `pytest` con las pruebas de numpy (piano-roll, simulación de errores, etiquetas, métricas, reporte) y una verificación de que los notebooks no traen salidas. No entrena nada.
3. **Reproducibilidad.** `requirements.txt` con versiones fijadas, semilla en el YAML del experimento, y registrar la versión de PyTorch y de la GPU de Colab. Cada corrida guarda el hash del commit.
4. **Configuración por archivo.** Cada experimento es un YAML en `configs/`; el notebook recibe la ruta del YAML. Así un resultado se puede repetir con el mismo archivo y el mismo commit.
5. **Seguimiento de experimentos.** Opción recomendada: Weights & Biases (plan gratuito académico) con el YAML, el hash del commit, las curvas y las métricas (F1 por clase, MAE en ms, sensibilidad por rama). Alternativa sin cuenta: un CSV `experimentos.csv` en Drive con una fila por corrida.
6. **Datos y artefactos fuera de Git.** El repositorio guarda código y configuración. PianoVAM (CC BY-NC 4.0, ~45 GB) no se sube. En Drive: `asistente_ritmo/feats/` (características en caché), `checkpoints/` y `resultados/`. Anotar en un `MANIFEST.md` qué grabaciones y qué splits se usaron. DVC con Drive como almacenamiento es opcional y más complejo: solo si el equipo lo necesita.
7. **Arranque en Colab.** Primera celda: leer el token de GitHub desde los *Secrets* de Colab (no pegarlo en el notebook), `git clone` o `git pull` de la rama indicada, `pip install -r requirements.txt` y `pip install -e .`, montar Drive y fijar la semilla.
8. **Control del conjunto de prueba.** Los splits salen siempre de `metadata.json`, por grabación. El conjunto `test` solo se evalúa al cierre de cada hito, nunca para elegir hiperparámetros (eso es `valid`).
9. **Versionado de modelos.** Cada checkpoint se nombra con fecha, rama y hash del commit y se guarda en Drive (o en Hugging Face Hub si se quiere compartir). Cada versión importante lleva una ficha corta (*model card*): datos usados, métricas, limitaciones (adultos, errores simulados) y licencias.
10. **Lista de revisión de cada Pull Request:** CI en verde; métricas comparadas con la línea base; semilla y configuración incluidas; sin datos ni pesos en el commit; documentación actualizada si cambió una decisión de diseño.
11. **Licencias y atribución.** PianoVAM es CC BY-NC (uso no comercial); los pesos de V2N son CC BY 4.0 (citar); revisar la licencia de la CRNN antes de redistribuir sus pesos.

### 12.4 Línea base y criterio para fusionar
- **Línea base mínima:** la misma GRU con la partitura como única entrada (sin video ni audio), y la sensibilidad por rama del notebook. Una rama de modelo solo se fusiona a `develop` si mejora la línea base en el conjunto `valid`.
- **Hito `v0.1-demo`:** el notebook corre completo en modo demo (datos sintéticos) en Colab.
- **Hito `v0.2-pianovam`:** extracción con V2N y CRNN sobre pocas grabaciones y entrenamiento real.
- **Hito `v1.0-entrega`:** resultados con split de prueba, informe y demostración del reporte de errores con compás y tiempo.

## 13. Notas para trabajar con el usuario

- Prefiere explicaciones con analogías y ejemplos tangibles; está aprendiendo estos temas en clase, así que no asumir conceptos no vistos (transformers, convolución 1D).
- Marcar siempre qué está verificado y qué no. No inventar APIs ni resultados.
- No incluir datos de contacto ni cuentas personales en archivos del repositorio.

## 14. Cómo se experimenta (resumen; detalle en `docs/EXPERIMENTOS.md`)

- Una corrida: `python -m asistente.experimento configs/base.yaml --set modelo.oculto=256`.
- Un barrido: `python -m asistente.experimento --barrido configs/E01_ablacion_ramas.yaml` (variantes × semillas; todas las variantes ven las mismas grabaciones y los mismos errores de valid gracias a `datos.semilla_datos`).
- Tabla: `python -m asistente.resumen E01_ablacion_ramas --salida docs/resultados/E01_ablacion_ramas.md`.
- Métrica para elegir: F1 macro (correcta, omitida, agregada) en valid. También F1 de avisos (lo que ve el estudiante) y MAE en notas desviadas comparado con predecir 0 ms. El conjunto test solo con `evaluacion.usar_test: true` al cierre de un hito.
- Línea base sin aprendizaje: `modelo.tipo: regla`. Si una red no la supera, no aporta.

