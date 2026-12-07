# Asistente de ritmo para piano con Deep Learning

**Informe final del proyecto**

- **Curso:** Deep Learning. Universidad Privada Antenor Orrego (UPAO), Ingeniería de Sistemas e Inteligencia Artificial.
- **Docente:** Mg. Walter Leturia.
- **Equipo:** Cabrera Mendoza Fabio Alejandro, Bazauri Villanueva Angel Sebastian, Salinas Rojas Joseph Kevin,
  Asuncion Chira Luis Gerardo, Baldeón Julca Rodrigo.
- **Fecha:** diciembre de 2026.
- **Código:** este repositorio (`src/asistente/`). Bitácora de experimentos: [`docs/EXPERIMENTOS.md`](EXPERIMENTOS.md).
  Tablas de resultados: [`docs/resultados/`](resultados/).

---

## Resumen

Los niños que estudian piano practican la mayor parte del tiempo sin su docente, y les cuesta mantener el pulso.
Proponemos un asistente que **compara lo que el estudiante toca con la partitura del ejercicio** y le dice qué
nota falló, en qué compás y tiempo, y por cuántos milisegundos se adelantó o se atrasó.

El asistente usa tres entradas, alineadas en una rejilla común de 40 ms: lo que **se ve** (el teclado en video,
procesado por V2N, un modelo de transcripción visual de piano), lo que **se oye** (el audio, procesado por la CRNN
de ByteDance, un modelo de transcripción de piano por audio) y lo que **debería tocarse** (la partitura). Los dos
detectores son modelos ya entrenados que usamos congelados (transfer learning por extracción de características).
Sobre ellos entrenamos una red nueva y discriminativa: una **GRU bidireccional** que decide, por tecla y cada 40 ms,
si la nota es correcta, omitida o agregada, y cuánto se desvió.

Como no tenemos permiso para grabar estudiantes, trabajamos con datos externos: partituras reales de iniciación
(Mutopia), interpretaciones reales de adultos (PianoVAM y MAESTRO) y errores del estudiante simulados, que dan
etiquetas exactas. En el conjunto de **test** de PianoVAM, con los detectores reales, el asistente encuentra los
errores con un **F1 de 0.902** (precisión 0.90, recall 0.90) y mide la desviación con un error medio de **43 ms**.
Una regla sin aprendizaje, en las mismas grabaciones, logra 0.489 y 54.5 ms. En partituras de iniciación con un
estudiante simulado de perfil niño, el F1 es 0.662 (regla: 0.436).

---

## 1. El problema

### 1.1 Contexto

En una clase de piano, el docente escucha al estudiante y le corrige el ritmo en el momento: "esa nota llegó
tarde", "te saltaste el La del compás 3". En casa, el estudiante practica solo, y los errores de ritmo se repiten
hasta volverse costumbre. Un metrónomo marca el pulso, pero no le dice al estudiante **qué** hizo mal.

### 1.2 Objetivo

Construir un asistente que, a partir de lo que toca el estudiante y de la partitura del ejercicio, le muestre:

- qué notas **no tocó**, cuáles **tocó de más** y cuáles tocó **fuera de tiempo**;
- **dónde** fue cada error: compás y tiempo de la partitura;
- **cuánto** se desvió, en milisegundos (tarde o antes de tiempo).

### 1.3 Requisitos del docente

De la retroalimentación del 14 de octubre:

1. Considerar el **video** como entrada (además del audio).
2. La entrada de la red debe incluir **lo que se toca y lo que debería tocarse** (la partitura). No basta con
   decir "se adelantó / no se adelantó".
3. La red debe ser **discriminativa**, no generativa.
4. Elegir el modelo con justificación técnica, usar **más de un dataset** y decidir si habrá transfer learning o
   fine-tuning.

### 1.4 Restricciones

- **No hay videos ni audios de estudiantes:** no se obtuvieron permisos. Todos los datos son externos y el
  estudiante se simula (sección 2.3).
- **GPU solo en Google Colab**, sin servidores propios.
- **Modelos del dominio del piano**, preferentemente publicados en literatura científica y con pesos abiertos.

---

## 2. Datos

### 2.1 Datasets usados

| Dataset | Qué aporta | Tamaño | Licencia | Uso en el proyecto |
|---|---|---|---|---|
| **PianoVAM** v1 (Hugging Face) | Video, audio, MIDI y esquinas del teclado de interpretaciones reales | 107 grabaciones (~45 GB) | CC BY-NC 4.0 | Interpretaciones reales; video y audio reales para los detectores |
| **MAESTRO** v3 (solo MIDI) | Interpretaciones reales de pianistas de concurso | 1276 interpretaciones | CC BY-NC-SA 4.0 | Más ritmo humano real para entrenar (nunca su audio: la CRNN se entrenó con él) |
| **Mutopia Project** | Partituras reales de iniciación en MIDI | 86 obras de 7 colecciones | Dominio público (65) y CC BY-SA (21) | Partituras de los ejercicios |

Las colecciones de Mutopia son: Burgmüller Op. 100, Czerny Op. 821 y Op. 840, Schumann Op. 68, Cuaderno de Anna
Magdalena Bach, Clementi Op. 36 y Kuhlau Op. 20. Ningún dato se sube al repositorio; cada script de descarga deja
un manifiesto con la licencia de cada archivo.

### 2.2 Separación en entrenamiento, validación y prueba

- **PianoVAM:** se usan los splits oficiales de su `metadata.json` (train 53, valid 9, test 9, más 28 de
  ext-train y 8 especiales). Todas son de adultos (20 a 39 años); 70 de nivel avanzado, 27 intermedio y 10
  principiante.
- **MAESTRO:** splits oficiales.
- **Mutopia:** cada obra se corta en tramos de unos 50 s. Se separa **por obra**, no por tramo, para que el
  modelo nunca haya visto la obra con la que se evalúa: train 112 tramos (61 obras), valid 16 (11 obras),
  test 21 (9 obras).
- Siempre **por grabación**, nunca por ventana: dos ventanas de la misma grabación se parecen demasiado y harían
  trampa.
- **Se elige con valid; test se mira una sola vez** al cierre de cada hito.

### 2.3 Cómo se adaptan los datos al problema

PianoVAM y MAESTRO son de adultos tocando obras completas, sin partitura ni errores marcados. Para convertirlos en
un problema de "estudiante contra partitura" tomamos estas decisiones:

1. **Errores simulados con etiquetas exactas.** Se parte de lo tocado y se altera la partitura (o al revés):
   si se quita una nota de la partitura, la nota tocada queda "de más"; si se agrega una nota a la partitura,
   queda "no tocada"; si se corre una nota de la partitura entre 60 y 300 ms, queda "desviada". Como nosotros
   fabricamos el error, sabemos exactamente dónde está. Las probabilidades usadas son 8 % de omitidas, 8 % de
   agregadas y 15 % de desviadas, y los errores se vuelven a sortear en cada época.
2. **Modo metrónomo** para los ejercicios de clase. En clase se practica con metrónomo y la partitura trae el BPM
   y el compás. Por eso, con Mutopia se parte de la partitura y se simula al estudiante: cada nota se separa del
   clic por una pequeña irregularidad y una deriva que se acumula y se corrige. Así se mide el atraso real
   respecto del pulso.
3. **Perfil "niño".** El niño toca más lento (50 a 80 BPM), más irregular y más suave, y tapa más el teclado.
   **Es una suposición de diseño, no una medición:** sirve para estimar el efecto del cambio de dominio de adultos
   a niños.
4. **Detectores simulados calibrados** (para iterar rápido, antes de tener los detectores reales). Imitan los
   errores típicos de cada detector (notas perdidas, tecla vecina, oclusión por la mano, armónicos de octava) y se
   ajustaron hasta dar el F1 publicado: video 0.906 contra 0.909 de V2N, audio 0.972 contra 0.967 de la CRNN. Un
   simulador perfecto (F1 = 1.000) hacía que cualquier método pareciera perfecto.
5. **Detectores reales** al final (sección 7.6): V2N y la CRNN sobre el video y el audio reales de PianoVAM.

---

## 3. Variables de entrada

Todo se lleva a un **reloj común**: el metrónomo marca 0 s, y el tiempo se divide en pasos de **40 ms** (25 por
segundo). La red mira **ventanas de 50 pasos (2 s)**, que avanzan de a 1 s.

| Entrada por paso | De dónde sale | Valores | Qué significa |
|---|---|---|---|
| **Video** | V2N congelado, salida *key hold* | 88 | Probabilidad de que cada tecla esté hundida |
| **Audio** | CRNN de ByteDance congelada, salida de inicio de nota (`reg_onset_output`) | 88 | Probabilidad de que cada tecla empiece a sonar. La CRNN da 100 pasos por segundo; se toma el máximo de cada 4 para pasar a 25 sin perder inicios |
| **Partitura** | Piano-roll del ejercicio (MIDI + BPM) | 88 | 1 si la tecla debe estar sonando en ese paso, 0 si no |

**Entrada por ventana: 50 × 264.** Las probabilidades de los detectores entran sin umbral: la red decide cuánto
confiar en cada una.

**Por qué las tres.** El video ve qué tecla se hundió pero tiene resolución de 40 ms y sufre cuando la mano tapa
el teclado. El audio tiene resolución de 10 ms en el inicio de la nota, pero se confunde con los armónicos. La
partitura dice qué se esperaba. El experimento E01 (sección 7.1) muestra qué aporta cada una.

---

## 4. Variables de salida

La red tiene dos salidas por ventana:

| Salida | Forma | Valores |
|---|---|---|
| **Estado** por tecla y paso | 50 × 88 × 4 | sin nota, correcta, omitida, agregada |
| **Desviación** por tecla y paso | 50 × 88 | ms de atraso (positivo = tarde, negativo = antes) |

La etiqueta de estado se marca **en toda la duración de la nota**, no solo en su inicio. Con solo el inicio, el
99.9 % de las celdas eran "sin nota" y la red aprendía a decir siempre "sin nota". La desviación sí se mide solo
en el inicio de cada nota.

**Del paso al compás.** El segundo de cada error se convierte a tiempo musical con el tempo de la partitura
(`pulso = t × BPM / 60`) y de ahí a compás y tiempo, con la cifra de compás real de la obra.

**Lo que ve el estudiante** (ejemplo real del asistente, en [`docs/ejemplo_reporte.md`](ejemplo_reporte.md)):

```
Ejercicio a 54 BPM en 4/4. Notas escritas: 156.
  Bien: 99 · No tocadas: 16 · De más: 17 · Fuera de tiempo: 41 (15 tarde, 26 antes)
Compás 1:
  - tiempo 3 · La3: no se tocó
  - tiempo 3.5 · Do4: 235 ms antes de tiempo (muy desviada)
Compás 2:
  - tiempo 4 · La4: no se tocó
  - tiempo 4.5 · Sol4: se tocó pero no está en la partitura
Compás 3:
  - tiempo 4 · Do4: 115 ms tarde
```

---

## 5. Arquitectura

### 5.1 Esquema general

```mermaid
flowchart LR
    V["Video del teclado<br/>800×144, gris, 25 fps"] --> V2N["V2N<br/>(congelado)"]
    A["Audio<br/>16 kHz"] --> CRNN["CRNN ByteDance<br/>(congelada)"]
    P["Partitura<br/>MIDI + BPM"] --> PR["Piano-roll"]
    V2N -- "key hold (88)" --> C["Concatenar<br/>50 × 264"]
    CRNN -- "inicios (88)" --> C
    PR -- "notas (88)" --> C
    C --> N["LayerNorm<br/>Linear 264→256<br/>ReLU"]
    N --> G["GRU bidireccional<br/>256 por sentido"]
    G --> E["Cabeza de estado<br/>50 × 88 × 4"]
    G --> D["Cabeza de desviación<br/>50 × 88"]
    E --> R["Reporte:<br/>compás, tiempo, ms"]
    D --> R
```

### 5.2 La red nueva

| Capa | Qué hace |
|---|---|
| LayerNorm (264) | Pone las tres entradas en la misma escala |
| Linear (264 → 256) + ReLU + Dropout 0.2 | Mezcla las tres fuentes en cada paso |
| **GRU bidireccional** (256 unidades por sentido) | Mira la ventana hacia atrás y hacia adelante: para saber si una nota llegó tarde, hay que ver dónde debía estar y dónde apareció |
| Linear (512 → 88 × 4) | Estado de cada tecla |
| Linear (512 → 88) | Desviación de cada tecla |

**Tamaño: 1 083 592 parámetros** (unas 26 veces menos que V2N, que tiene ~28.2 M).

### 5.3 Por qué esta arquitectura

- **Discriminativa** (requisito 3): la red clasifica y mide; no genera música.
- **Recurrente:** el ritmo es una secuencia, y la GRU (vista en clase) guarda memoria de lo que pasó antes. Se
  comparó con otras opciones en E02 (datos sintéticos, 3 semillas):

| Variante | F1 macro | Comentario |
|---|---|---|
| **GRU bidireccional** | **0.714** | La mejor |
| MLP (sin memoria) | 0.682 | No ve el contexto temporal |
| GRU causal (solo pasado) | 0.677 | Peor, pero serviría para corregir en vivo |
| LSTM bidireccional | 0.676 | Más parámetros, sin mejora |
| GRU bidireccional de 2 capas | 0.651 | Más profunda, peor |

- **Capacidad y entrenamiento:** con 128 unidades y 15 épocas (la configuración inicial) la red ni siquiera
  superaba a una regla sin aprendizaje (E00: 0.666 contra 0.689). Con 256 unidades y 80 épocas, sí (E03, E10).
- **No causal:** la biGRU usa el futuro de la ventana, así que el reporte llega al terminar cada ventana de 2 s,
  no nota por nota. Para una clase de práctica es aceptable.

---

## 6. Transfer learning

### 6.1 Modelos preentrenados elegidos

Buscamos modelos **del dominio del piano**, publicados y con pesos abiertos, y descartamos los genéricos.

| | **V2N** (video) | **CRNN de ByteDance** (audio) |
|---|---|---|
| Publicación | Kim, Sohn, Nam y Lerch, *Multi-Task Multi-Frame Visual Piano Transcription*, ISMIR 2026 | Kong et al., *High-resolution Piano Transcription with Pedals by Regressing Onset and Offset Times*, 2021 |
| Arquitectura | ResNet-18 en gris sobre 5 cuadros + 3 bloques convolucionales (de Conformer, sin autoatención) + 4 cabezas BiLSTM(256) | 4 submódulos (velocidad, inicio, cuadro, final), cada uno con 4 bloques convolucionales, FC 768 y 2 biGRU(256) |
| Parámetros | ~28.2 M | ~20.2 M |
| Entrenado con | PianoVAM | MAESTRO v2 |
| Entrada | Video del teclado enderezado, 800×144, gris, 25 fps | Log-mel de 229 bandas, 16 kHz, saltos de 10 ms |
| Salida usada | *key hold* por tecla | inicio de nota por tecla (`reg_onset_output`) |
| F1 publicado | 0.909 (frame) | 0.967 (onset) |
| Licencia | Código MIT, pesos CC BY 4.0 | Paquete `piano_transcription_inference`, pesos en Zenodo |

**Descartados:** Video2Roll / Audeo (F1 56.4 %, un solo pianista, pesos sin licencia), Onsets and Frames (código
en TensorFlow 1.15, obsoleto), Sight to Sound (sin código oficial), MidiBERT-Piano y hFT-Transformer (transformers
grandes, tema avanzado para el curso), Transkun (salida MIDI, no probabilidades por paso), y modelos que comparan
audio con partitura sintetizada (sin código ni pesos confirmados).

**Rama de partitura sin modelo preentrenado.** La partitura ya es una señal limpia y simbólica: entra directo a la
GRU. La alternativa (el codificador de PianoTree VAE) es parte de un modelo generativo, trabaja con segmentos de 8
tiempos y repertorio adulto, y no se confirmó que tenga pesos publicados.

### 6.2 Estrategia

1. **Extracción de características:** V2N y la CRNN quedan **congelados**. Sus salidas se calculan una vez y se
   guardan en disco; solo se entrena la red nueva (lr 1e-3). Así cada época cuesta segundos y no horas.
2. **Fine-tuning:** la decisión se tomó con datos (sección 7.6):
   - **Los detectores no se afinan.** Con PianoVAM real ya rinden lo publicado (V2N 0.918, CRNN 0.969 en test),
     y V2N se entrenó con el train de PianoVAM: no hay margen que justifique el costo.
   - **Se afina nuestra red** con las salidas reales de los detectores (lr 1e-4, diez veces menor), partiendo de
     la red entrenada con detectores simulados. Gana a entrenarla desde cero (E27).

---

## 7. Entrenamiento y resultados

### 7.0 Cómo se entrena y cómo se mide

**Pérdida:** entropía cruzada ponderada para el estado (peso de cada clase proporcional a la raíz de la razón de
frecuencias, con tope de 30; sin pesos, la red colapsa a "sin nota", E04) más *smooth L1* para la desviación, solo
en los inicios de nota.

**Configuración final:** AdamW, lr 1e-3, lotes de 32, *weight decay* 1e-4, hasta 80 épocas con parada temprana
(paciencia 25), recorte de gradiente 1.0. Aumento de datos: desfase aleatorio de hasta 120 ms entre audio y video,
para que la red no dependa de una sincronización perfecta (E06, E10).

**Protocolo:** pregunta e hipótesis escritas antes de correr; **3 semillas** (media ± desviación); se elige en
valid y test se mira una sola vez; siempre se compara contra una **regla sin aprendizaje** (si la red no la supera,
no aporta).

**Métricas:**

| Métrica | Qué mide | Analogía |
|---|---|---|
| **F1 macro** | Aciertos celda por celda (tecla × 40 ms) en correcta, omitida y agregada, promediados | Corregir un dictado letra por letra |
| **F1 de avisos** | Cada error del estudiante cuenta una vez (tipo, tecla e instante, tolerancia de 80 ms). Es lo que ve el estudiante | Corregir por palabras: una palabra mal escrita es un error, no cinco |
| **ms en notas desviadas** | Error medio al medir la desviación, solo en notas que de verdad se desviaron (≥ 50 ms) | Qué tan bien mide el reloj cuando sí hay atraso |

### 7.1 La partitura es imprescindible (E01)

Se entrenó la misma red quitando entradas (modo metrónomo, datos sintéticos):

| Entradas | F1 macro |
|---|---|
| **Video + audio + partitura** | **0.714** |
| Partitura + video | 0.713 |
| Partitura + audio | 0.353 |
| Solo partitura | 0.349 |
| Video + audio, **sin partitura** | 0.425 (omitidas: 0.047) |

Sin partitura, la red no puede saber qué nota faltó (F1 de omitidas 0.047): **respalda el requisito 2 del
docente**. El video es la fuente más informativa sobre qué tecla se tocó. El audio casi no cambia el F1 macro
en este experimento; la red aprende a usarlo cuando se entrena con desfase audio/video (E10).

### 7.2 Recorrido del proyecto

| Etapa | Qué cambió | Resultado en valid |
|---|---|---|
| E00 | Red del cuaderno inicial (128 unidades, 15 épocas) | F1 macro 0.666: **no supera a la regla** (0.689) |
| E02-E04, E10 | GRU bidireccional de 256, 80 épocas, pesos de raíz | 0.787 contra 0.700 de la regla (adulto) |
| E05 | Cambio de dominio adulto → niño | Entrenar solo con adultos: 0.544; mezclar perfiles: 0.600 |
| E11 | **Híbrido:** la red decide el estado y una regla mide los ms en el inicio escrito | 0.834 de F1 macro, 0.722 de avisos, 32 ms |
| E15 | Partituras reales de Mutopia en lugar de melodías al azar | F1 en obras reales: 0.641 → 0.765 |
| E16-E18 | Más datos: 112 tramos de partituras; PianoVAM + MAESTRO | 0.817 en partituras; 0.780 en PianoVAM con 96 grabaciones (sigue subiendo) |
| E19-E20 | Red sola contra híbrido, medidos igual | En PianoVAM con 192 grabaciones, la red sola es la mejor (avisos 0.754) |
| E21-E24 | Mejoras en cómo se deciden los avisos, **sin reentrenar** | Avisos: 0.649 → 0.685 en partituras; 0.731 → 0.861 en PianoVAM |

**Las mejoras de E21 a E24, en palabras simples:**

- **E21, dos relojes mejor que uno:** los ms del aviso son el promedio de lo que mide la red y lo que mide la regla.
- **E22, tarde no es "no tocada":** si una nota se tocó muy lejos de su lugar pero el audio encuentra esa tecla
  cerca, se avisa como "tarde" o "antes", no como "no se tocó".
- **E23, un golpe explica una sola nota:** cuando la misma tecla se repite, cada golpe de audio se empareja con
  una sola nota escrita.
- **E24, el audio decide lo "de más":** una nota de más se avisa si hay un golpe de audio que no corresponde a
  ninguna nota escrita.

### 7.3 Test con detectores simulados (E25, cierre del primer hito)

F1 de avisos en test (3 semillas):

| Etapa | Partituras (21 tramos, perfil niño) | PianoVAM (9 grabaciones) |
|---|---|---|
| Regla sola (sin red) | 0.436 | 0.431 |
| Híbrido (E11) | 0.624 | 0.794 |
| Red sola | 0.629 | 0.805 |
| **Final (E21-E24)** | **0.662** | **0.913** |
| ms en notas desviadas (regla → final) | 71 → 54 | 51 → 40 |

El orden se mantiene en test: regla < híbrido < red sola < final, en todas las semillas.

### 7.4 Detectores reales

V2N y la CRNN se ejecutaron sobre el video y el audio reales de PianoVAM (Colab con GPU), con el mismo
preprocesamiento que sus autores (verificado: los pesos de V2N cargan completos, y en una grabación de prueba
nuestras predicciones coinciden en 0.988 con las publicadas por los autores).

| F1 contra el MIDI real | train | valid | test | Publicado |
|---|---|---|---|---|
| V2N (*key hold*) | 0.918 (vistas al entrenar V2N) | 0.886 | **0.918** | 0.909 |
| CRNN (inicios) | 0.949 | 0.965 | **0.969** | 0.967 |

El desfase entre audio y video fue de 0 ms en 32 de las 33 grabaciones medidas.

### 7.5 La red con detectores reales sin afinar (E26)

Las redes entrenadas con detectores simulados, aplicadas a las salidas reales, bajan: avisos de 0.913 (simulado) a
0.824 en test. La mayor caída está en los avisos "de más": el video real enciende tramos de teclas sin golpe de
audio, algo que el simulador no imitaba bien.

### 7.6 Fine-tuning de nuestra red con salidas reales (E27): resultado final

Se probaron tres opciones con 24 grabaciones reales de train, elegidas en valid real (9 grabaciones, 3 semillas):

| Opción (valid) | F1 macro | Avisos (`golpe_libre`) |
|---|---|---|
| Red de E20 sin afinar | 0.605 | 0.839 |
| Desde cero con las 24 grabaciones reales | 0.756 | — |
| Afinar + MAESTRO simulado | 0.791 | — |
| **Afinar la red de E20 (lr 1e-4, 30 épocas)** | **0.798** | **0.860** |

Afinar gana en las 3 semillas. Es la idea del transfer learning aplicada a nuestra propia red: ya sabe la tarea
(aprendida con 192 grabaciones simuladas) y solo tiene que acostumbrarse a las señales reales.

**Resultado final en test** (una sola vez, 9 grabaciones de PianoVAM, detectores reales, 3 semillas):

| | Regla sola | Red de E20 sin afinar | **Red afinada (E27)** |
|---|---|---|---|
| F1 macro de la red | — | 0.685 | **0.854** |
| Avisos: híbrido | — | 0.661 | 0.774 |
| Avisos: red sola | — | 0.651 | 0.785 |
| Avisos: final | 0.489 | 0.822 | 0.887 |
| **Avisos: `golpe_libre`** | — | 0.882 | **0.902** |
| Precisión / recall (`golpe_libre`) | — | — | **0.90 / 0.90** |
| Avisos "de más" (final) | — | 0.658 | 0.812 |
| ms en notas desviadas | 54.5 | 46.3 | **42.7** |

(`golpe_libre` es la variante de E24 recomendada para PianoVAM: avisa una nota "de más" con cualquier golpe de
audio libre. En ejercicios lentos de partituras se usa la variante final.)

**En una línea:** de cada 10 errores reales, el asistente encuentra 9, y de cada 10 avisos que da, 9 son errores
reales; la desviación se mide con 43 ms de error medio, contra 54.5 ms de una regla sin aprendizaje.

---

## 8. Limitaciones

1. **Ningún niño real.** Todas las interpretaciones son de adultos (PianoVAM, MAESTRO); el perfil niño es una
   suposición. En partituras con perfil niño el F1 baja a 0.662: es la cifra más cercana al uso real, y la más
   incierta.
2. **Errores simulados.** Son más limpios que los de un estudiante real (que, por ejemplo, se detiene, repite o
   cambia de tempo).
3. **Tempo fijo y ejecución de corrido.** Si el estudiante se salta o repite compases, el compás del reporte se
   desfasa. Falta una alineación tipo DTW.
4. **Desviaciones chicas.** Lo que más se escapa son atrasos de 50 a 100 ms (en partituras, F1 de "tarde" 0.585).
5. **No es en vivo.** La GRU bidireccional da el reporte al terminar cada ventana de 2 s.
6. **Pocos datos de validación reales:** 9 grabaciones. Diferencias menores que unas dos desviaciones entre
   semillas no se consideran mejoras.
7. **Licencias no comerciales:** PianoVAM (CC BY-NC) y MAESTRO (CC BY-NC-SA) limitan el proyecto a uso académico.

---

## 9. Trabajo futuro

1. **Grabaciones de estudiantes reales**, con los permisos correspondientes, para validar el perfil niño y afinar
   la red con ellas (el mismo procedimiento de E27).
2. **Versión en vivo:** entrenar una GRU causal (solo pasado) que imite a la bidireccional (destilación
   maestro-alumno), para avisar nota por nota.
3. **Alineación con la partitura** (tipo DTW) para soportar saltos, repeticiones y cambios de tempo.
4. **Lectura de MusicXML**, para usar las partituras que el docente ya tiene.
5. **Más colecciones de Mutopia** (obras nuevas): la curva de datos aún no se aplana del todo.

---

## 10. Reproducibilidad

- **Código** en `src/asistente/` con 84 pruebas automáticas (`pytest`, CPU, sin datos) y CI en GitHub Actions
  (`ruff`, verificación de notebooks sin salidas, pruebas).
- **Un experimento = un YAML** en `configs/` con pregunta, hipótesis, variantes y semillas. Ejemplo:

```bash
python -m asistente.experimento --barrido configs/E27_afinar_reales.yaml
```

- **Registro:** cada corrida guarda una fila en `registro/experimentos.csv` con el commit, la configuración y las
  métricas. Las tablas de `docs/resultados/` se generan con `python -m asistente.resumen`.
- **Colab:** `notebooks/Experimentos_colab.ipynb` solo orquesta (clona el repositorio, instala, monta Drive y
  llama a los módulos).
- **Datos y pesos fuera de Git**, en Drive.

---

## Referencias

1. Kim, Sohn, Nam y Lerch (2026). *Multi-Task Multi-Frame Visual Piano Transcription*. ISMIR.
   arXiv:2608.03419. Código: github.com/yonghyunk1m/V2N.
2. Kong, Q. et al. (2021). *High-resolution Piano Transcription with Pedals by
   Regressing Onset and Offset Times*. IEEE/ACM TASLP. arXiv:2010.01815.
3. PianoVAM v1. Dataset de video, audio y MIDI de piano. Hugging Face: `PianoVAM/PianoVAM_v1`. CC BY-NC 4.0.
4. Hawthorne, C. et al. (2019). *Enabling Factorized Piano Music Modeling and Generation with the MAESTRO
   Dataset*. ICLR.
5. Mutopia Project. Partituras de música clásica de dominio público y con licencias libres. mutopiaproject.org.
6. Cho, K. et al. (2014). *Learning Phrase Representations using RNN Encoder-Decoder for Statistical Machine
   Translation*. EMNLP. (GRU)
7. Wang, Z. et al. (2020). *PianoTree VAE: Structured Representation Learning for Polyphonic Music*. ISMIR.
   arXiv:2008.07118.
