# Bitácora de experimentos

Registro de lo que se probó, por qué y qué salió. Cada número sale de `registro/experimentos.csv`
(una fila por corrida, con el commit y la configuración) y se puede repetir con:

```bash
git checkout <commit>
python -m asistente.experimento --barrido configs/<experimento>.yaml
```

## Protocolo (reglas para que los resultados valgan)

1. **Pregunta e hipótesis antes de correr.** Van en el YAML del barrido (`pregunta`, `hipotesis`). Si el
   resultado contradice la hipótesis, se anota, no se borra.
2. **Mismos datos para todas las variantes.** `datos.semilla_datos` fija las grabaciones y los errores de
   valid. `semilla` cambia la inicialización de la red y los errores sorteados en entrenamiento.
3. **Al menos 3 semillas** y se reporta media ± desviación estándar. Una diferencia menor que la desviación
   entre semillas no es una mejora.
4. **Se elige con valid, nunca con test.** El test solo se mira al cierre de un hito (`evaluacion.usar_test`).
5. **Separación por grabación**, nunca por ventana.
6. **Comparar siempre contra una línea base:** la regla sin aprendizaje (`modelo.tipo: regla`) y, según la
   sección 12.4 de `CLAUDE.md`, la red con solo la partitura.

## Métricas (qué mide cada una)

| Métrica | Qué mide | Analogía |
|---|---|---|
| F1 por clase | Aciertos celda por celda (tecla × paso de 40 ms) en correcta, omitida y agregada | Corregir un dictado letra por letra |
| **F1 macro** | Promedio de las tres anteriores. **Métrica para elegir** | La nota final promediando las tres partes del examen |
| F1 de avisos | Cada error del estudiante cuenta una vez (tecla + instante, tolerancia de 2 pasos = 80 ms), como en el reporte | Corregir por palabras: una palabra mal escrita es un error, no cinco |
| MAE desviadas (ms) | Error en ms solo en notas que de verdad se desviaron (≥ 50 ms) | Qué tan bien mide el reloj cuando sí hay atraso |
| MAE todas (ms) | Error en ms en todas las notas emparejadas. Comparar con "predecir 0" | Solo el 15 % de las notas se desvía: predecir siempre 0 ya da un número bajo, y por eso esta métrica sola engaña |
| Sensibilidad por rama | F1 macro al poner en cero una entrada en la evaluación (sin reentrenar) | Tapar un ojo y ver cuánto empeora la vista |

## Decisiones sobre los datos (adaptación del dataset)

**D1. Detectores simulados calibrados** (`datos.detector: calibrado`, `src/asistente/sintetico.py`). El
simulador del notebook era casi perfecto, y con él cualquier método salía con F1 cercano a 1, así que no
se podían comparar métodos. El nuevo agrega los errores típicos de cada detector:

- **Video:** notas perdidas, tecla vecina encendida, bordes corridos en el tiempo y oclusión por la mano.
- **Audio:** inicios perdidos, armónicos en la octava y jitter de unos 8 ms.

Los parámetros se ajustaron para acercarse a lo publicado (`python scripts/calibrar_detectores.py`, 8 grabaciones):

| Perfil | Detector | F1 frame video | F1 onset audio |
|---|---|---|---|
| adulto | simple (notebook) | 1.000 | 1.000 |
| adulto | **calibrado** | **0.906** | **0.972** |
| niño | calibrado | 0.859 | 0.876 |
| *referencia publicada* | V2N en PianoVAM / CRNN en MAESTRO | *0.909* | *0.967* |

**D2. Perfil "niño"** (`datos.perfil_train/perfil_eval: nino`). Es una **suposición de diseño, no una medición**:
el niño toca más lento (50 a 80 BPM), con más irregularidad (jitter de 40 ms y deriva del tempo), más
suave (inicios de audio más débiles) y tapa más el teclado. Sirve para medir el efecto del cambio de dominio
(PianoVAM es de adultos) y probar métodos para compensarlo (E05). Hay que reemplazarlo por datos reales
cuando existan.

**D3. Cambios respecto al notebook:**

- 12 grabaciones de entrenamiento en lugar de 6 (son sintéticas y baratas).
- Las notas omitidas ya no se solapan con otra nota de la misma tecla. Antes solo se revisaba el inicio, y
  una etiqueta podía pisar a otra.
- La evaluación se hace sobre la grabación completa, promediando las ventanas donde se solapan. Antes se
  evaluaba ventana por ventana, y cada paso contaba dos veces por el solape del 50 %.

**D4. Fuente intermedia `pianovam_midi`:** notas reales de PianoVAM (interpretaciones humanas, del MIDI)
con detectores simulados calibrados. Permite entrenar con ritmo humano real antes de tener V2N listo.
**No ejecutada todavía.**

**D5. Modo metrónomo como base desde E01** (`simulacion.modo: desde_partitura`). Responde a cómo se
practica en clase: con metrónomo a tempo lento, y con una partitura que trae el BPM y el compás. El
asistente los lee de la partitura y se ajusta a ese ritmo. Por eso se invierte la simulación:

- **Antes (`desde_tocado`, notebook):** se partía de lo tocado y se fabricaba la partitura. El jitter
  natural del intérprete quedaba absorbido en la partitura y nunca se medía.
- **Ahora (`desde_partitura`):** se parte de la partitura del ejercicio (notas exactas en la rejilla del
  pulso, compás de 2/4, 3/4 o 4/4 y BPM dentro del rango del perfil) y se simula al estudiante. Cada inicio
  se separa del clic por jitter más una deriva que se acumula y se corrige (AR(1)); los acordes comparten
  la deriva. Encima se agregan los errores (omitida, agregada, desviada de 60 a 300 ms). Lo tocado y los
  detectores se vuelven a sortear en cada época.
- **Resultado:** ahora se mide de verdad el atraso respecto al clic. En valid, el 14 % de las notas
  emparejadas se desvía al menos 50 ms en el perfil adulto y el 27 % en el perfil niño. Las suposiciones
  (jitter de 12 ms en adulto; jitter de 30 ms más deriva de 10 ms en niño) están en `sintetico.PERFILES`.
- **Reporte:** el compás del aviso sale de la partitura de cada ejercicio, ya no queda fijo en 4/4.
- **Variante opcional:** el pulso del metrónomo como 2 entradas extra (`modelo.entradas` con `pulso`,
  entrada de 266). Se evalúa en E08.
- **Alcance:** PianoVAM no tiene partitura ni metrónomo, así que con datos reales sigue el modo
  `desde_tocado`. E00 quedó fijado a ese modo en su YAML para poder repetirlo igual.

**D6. `metadata.json` de PianoVAM verificado** (29 de noviembre de 2026, `scripts/inspeccionar_metadata.py`):

- **Estructura:** un dict `{"0": {...}, ..., "106": {...}}`. El nombre de cada grabación está en
  `record_time` (formato `YYYY-MM-DD_HH-MM-SS` en las 107).
- **Splits** (campo `split`): train 53, valid 9, test 9, ext-train 28, special(blurry) 7, special(4hands) 1.
- **Nivel** (`P1_skill`): Advanced 70, Intermediate 27, Beginner 10. **Edad** (`P1_age`): 20-29 o 30-39.
  No hay niños.
- **Los principiantes no sirven para validar:** de las 10 grabaciones Beginner, 8 están en ext-train,
  1 en test y 1 en blurry; ninguna en train ni en valid. Para usarlas habría que entrenar con ext-train.
- **Esquinas del teclado:** vienen como texto `"x, y"` en `Point_LT/RT/RB/LB` (sup-izq, sup-der, inf-der,
  inf-izq) y están en las 107 grabaciones. **Error encontrado:** el notebook pasaba ese texto sin
  convertir a `cv2.getPerspectiveTransform`, así que el modo `pianovam` habría fallado. Ya está corregido.
- **Descarga desde este entorno:** hizo falta `HF_HUB_DISABLE_XET=1` y permitir `huggingface.co`,
  `cas-bridge.xethub.hf.co` y `us.aws.cdn.hf.co`. En Colab no hace falta nada de esto.

**D7. Perfil `pianovam` para los detectores simulados.** Con notas reales del MIDI de PianoVAM, el perfil
adulto (calibrado con ejercicios lentos) daba un F1 de video de 0.820, cuando V2N logra 0.909 justamente
en PianoVAM. Las notas reales son mucho más cortas (mediana de 0.06 a 0.18 s, es decir, 2 a 4 pasos) y en
ellas los bordes pesan más. Se recalibró sobre 8 grabaciones reales de 180 s (`python
scripts/calibrar_detectores.py --pianovam`):

| Perfil | F1 frame video | F1 onset audio |
|---|---|---|
| adulto | 0.820 | 0.977 |
| **pianovam** | **0.905** | **0.970** |
| *referencia* | *0.909* | *0.967* |

**Cambio de dominio visible en los datos:** los adultos de PianoVAM tocan de 3.5 a 12 notas por segundo,
con notas muy cortas y un rango de casi todo el teclado. Los ejercicios de clase son lentos y con notas
largas. Un posprocesado que sirve en un dominio (mínimo de 3 pasos) puede ser dañino en el otro (E09).

**D8. Partituras reales de iniciación (Mutopia Project).** Al no haber grabaciones propias (no habrá
permisos), los datos externos son la base del proyecto. Para la *partitura* se reemplazó el generador de
melodías al azar por obras pedagógicas reales: 86 MIDI de 7 colecciones (Burgmüller Op. 100, Czerny Op. 821
y Op. 840, Schumann Op. 68, Cuaderno de Anna Magdalena Bach, Clementi Op. 36 y Kuhlau Op. 20), descargadas
con `scripts/descargar_partituras.py`. 65 son de dominio público y 21 tienen licencia CC BY-SA; la licencia
de cada una queda en el manifiesto, y los datos no se suben al repositorio.
- **Por qué Mutopia:** CIPI (652 obras con nivel de dificultad de Henle) se entrega solo a pedido; PDMX
  (más de 250 mil MusicXML) no trae nivel de dificultad. Mutopia ofrece MIDI listos y abiertos.
- **Cómo se usan** (`partituras.py`):
  - Se lee la cifra de compás real (2/2, 2/4, 3/4, 3/8, 4/4, 6/8). El pulso se cuenta en la unidad del
    denominador (6/8 → 6 corcheas por compás).
  - El tempo es de práctica, sorteado del perfil (niño: 50-80 por negra), no el de la obra.
  - Cada obra se corta en tramos de unos 50 s que empiezan en barra de compás: 149 tramos de 81 obras.
  - **Separación por obra:** train 112 tramos de 61 obras, valid 16 tramos de 11 obras, test 21 tramos de 9
    obras.
  - El estudiante, sus errores y los detectores siguen simulados (D5).
- **Limitación:** con anacrusa, las barras del tramo quedan corridas.

**D9. MAESTRO v3 (solo MIDI) como segundo dataset de interpretaciones reales.** 1276 interpretaciones de
pianistas de concurso (CC BY-NC-SA 4.0; archivo de MIDI de 56 MB). Fuente `maestro_midi`, con los splits
oficiales y los detectores simulados con el perfil `pianovam` (video 0.85-0.94, audio cerca de 0.97 en sus
notas). **Nunca se usa su audio:** la CRNN se entrenó con MAESTRO. Se combina con PianoVAM con
`fuente: pianovam_midi+maestro_midi`. Se evalúa en E16.

## Resultados

Todos los resultados de esta sección son con **datos sintéticos** (detector calibrado), en el conjunto
valid (4 grabaciones de 60 s) y en CPU. E00 usa el modo `desde_tocado`; desde E01, el modo metrónomo (D5).

### E00 — Líneas base

Configuración: `configs/E00_lineas_base.yaml`. Tabla completa: [`resultados/E00_lineas_base.md`](resultados/E00_lineas_base.md).

Commit `9de34c5`, 3 semillas, media ± desviación estándar. "post3" = posprocesado que solo avisa
omitida/agregada si el tramo dura al menos 3 pasos (120 ms); no cambia el F1 por celda, solo los avisos.
La regla es determinista: sus 3 semillas dan lo mismo, por construcción.

| Variante | F1 macro | F1 omitida | F1 agregada | F1 avisos | MAE desviadas (ms) | Parámetros |
|---|---|---|---|---|---|---|
| regla (sin aprendizaje) | 0.689 | 0.583 | 0.551 | 0.241 | **59.1** | 0 |
| regla_post3 | 0.689 | 0.583 | 0.551 | **0.474** | **59.1** | 0 |
| gru_cuaderno (15 épocas) | 0.666 ± 0.010 | 0.505 ± 0.059 | 0.553 ± 0.086 | 0.218 ± 0.017 | 91.4 ± 12.6 | 345 672 |
| gru_cuaderno_post3 | 0.666 ± 0.010 | 0.505 ± 0.059 | 0.553 ± 0.086 | 0.314 ± 0.019 | 91.4 ± 12.6 | 345 672 |
| mlp_40ep_post3 | 0.740 ± 0.021 | 0.618 ± 0.089 | 0.652 ± 0.031 | 0.400 ± 0.014 | 142.9 ± 4.2 | 107 720 |
| **gru_40ep_post3** | **0.759 ± 0.013** | **0.640 ± 0.044** | **0.688 ± 0.017** | 0.395 ± 0.009 | 76.0 ± 4.5 | 345 672 |

Referencia: predecir siempre 0 ms da 178 ms de MAE en notas desviadas.

Sensibilidad por rama (F1 macro al apagar una entrada en la evaluación):

| Variante | Completo | Sin video | Sin audio | Sin partitura |
|---|---|---|---|---|
| regla | 0.689 | 0.048 | 0.689 | 0.045 |
| gru_cuaderno | 0.666 | 0.334 | 0.543 | 0.059 |
| mlp_40ep | 0.740 | 0.332 | 0.663 | 0.065 |
| gru_40ep | 0.759 | 0.186 | 0.599 | 0.052 |

**Conclusiones**

1. **Con la configuración del notebook (15 épocas) la GRU no supera a la regla sin aprendizaje.** Saca F1
   macro 0.666 contra 0.689 y mide peor la desviación (91 contra 59 ms). Está corta de entrenamiento: con
   40 épocas sube a 0.759, unas 5 desviaciones estándar por encima de la regla. La mejor época promedio
   fue la 31, así que no conviene bajar de 40.
2. **La recurrencia aporta sobre todo en la desviación.** El MLP (sin contexto temporal) llega casi al mismo
   F1 macro que la GRU (0.740 contra 0.759, diferencia de apenas 1 a 1.5 desviaciones), pero mide la
   desviación mucho peor (143 contra 76 ms). Tiene sentido: para medir un atraso hay que comparar el inicio
   en la partitura con el inicio en el audio, que están a varios pasos de distancia, y eso exige memoria.
3. **El posprocesado es un cambio de método barato y grande.** Ignorar tramos de menos de 3 pasos sube el
   F1 de avisos de 0.241 a 0.474 en la regla y de 0.218 a 0.314 en la GRU, sin reentrenar.
4. **En avisos, la regla (0.474) todavía le gana a la GRU (0.395).** La GRU iguala o supera a la regla en
   omitida y agregada, pero avisa mal las desviaciones (F1 de aviso "tarde" 0.32 contra 0.65). **La
   desviación es hoy el punto débil de la red.** Su pérdida solo actúa en el ~1 % de las celdas (los
   inicios) y pesa igual que la de estado. Se estudia en E04 (`lam_dev`).
5. **La partitura es imprescindible:** sin ella, el F1 macro cae a ~0.05 en todos los métodos. Esto confirma
   el requisito del profesor de que la entrada incluya lo que debería tocarse. E01 lo prueba
   reentrenando sin esa rama, no solo apagándola.
6. La regla tiene un punto ciego: nunca detecta notas tocadas antes de tiempo (F1 de aviso "temprano" 0.00).
   El tramo adelantado queda fuera de la partitura y lo marca como "agregada".

**Decisión:** a partir de E01, base de 40 épocas y posprocesado de 3 pasos (ya puesto en `comunes` de
cada barrido). Línea base que hay que superar: regla_post3.

### Nota sobre los commits del registro

Las filas de E01 a E10 citan varios commits (E10: `ee90ed1`): `5ac49f4`, `1fde4ac`, `5720f19` y los de las filas parciales
del registro. Entre esos commits solo cambiaron el registro, la documentación y el código de PianoVAM (D6,
D7). El código que usan los experimentos sintéticos es idéntico en todos, así que cualquiera de ellos
reproduce los números. E09 corre con `1fde4ac`, o posterior.

### E01 — Ablación de ramas (modo metrónomo)

Tabla: [`resultados/E01_ablacion_ramas.md`](resultados/E01_ablacion_ramas.md). 40 épocas, posprocesado de
3 pasos, 3 semillas. Cada variante se **reentrena** sin la rama, no solo se apaga en la evaluación.

| Variante | F1 macro | F1 omitida | F1 agregada | F1 avisos | MAE desviadas (ms) |
|---|---|---|---|---|---|
| regla | 0.700 | 0.513 | 0.667 | **0.431** | **71.8** |
| completo (video + audio + partitura) | **0.714 ± 0.018** | 0.656 ± 0.019 | 0.565 ± 0.040 | 0.400 ± 0.022 | 88.1 ± 3.7 |
| partitura + video | 0.713 ± 0.015 | 0.640 ± 0.027 | 0.577 ± 0.023 | 0.403 ± 0.014 | 89.9 ± 2.4 |
| partitura + audio | 0.353 ± 0.009 | 0.190 ± 0.045 | 0.035 ± 0.042 | 0.040 ± 0.030 | 107.3 ± 9.2 |
| solo partitura (línea base 12.4) | 0.349 ± 0.003 | 0.193 ± 0.013 | 0.004 ± 0.006 | 0.032 ± 0.002 | 114.5 ± 4.7 |
| sin partitura (video + audio) | 0.425 ± 0.012 | **0.047 ± 0.009** | 0.360 ± 0.035 | 0.086 ± 0.020 | 153.9 ± 3.4 |

1. **Sin partitura, la red no puede detectar omisiones** (F1 0.047): no sabe qué debía sonar. Es la
   evidencia experimental del requisito del profesor: la entrada tiene que incluir lo que se toca y lo que
   debería tocarse.
2. **Toda la red se apoya en el video.** Partitura + video rinde igual que el modelo completo (0.713
   contra 0.714). **El audio, tal como entra hoy, no aporta**, ni siquiera en la desviación en ms
   (90 contra 88 ms), cuando se esperaba que la ayudara por su resolución de 10 ms. Posible causa: el
   inicio de audio es un pulso de 1 paso entre 88 teclas, una señal muy escasa frente al video, que marca
   toda la duración de la nota. Es una línea de mejora (por ejemplo, ensanchar el pulso de audio o darle
   su propia proyección antes de juntarlo con el resto).
3. Solo partitura (la línea base mínima de 12.4) da 0.349: cualquier variante con video la supera con
   holgura.
4. **En modo metrónomo, la GRU del notebook (128 unidades, 40 épocas) apenas empata con la regla.** En
   E03 se ve que es por falta de capacidad y de entrenamiento.

### E02 — Arquitectura del núcleo temporal

Tabla: [`resultados/E02_arquitectura.md`](resultados/E02_arquitectura.md).

| Núcleo | F1 macro | F1 avisos | MAE desviadas (ms) | Parámetros |
|---|---|---|---|---|
| MLP (sin contexto) | 0.682 ± 0.010 | 0.311 ± 0.013 | 131.4 ± 1.8 | 107 720 |
| GRU causal (unidireccional) | 0.677 ± 0.015 | 0.327 ± 0.021 | 101.6 ± 1.4 | 190 280 |
| **GRU bidireccional** | **0.714 ± 0.018** | **0.400 ± 0.022** | **88.1 ± 3.7** | 345 672 |
| LSTM bidireccional | 0.676 ± 0.013 | 0.344 ± 0.016 | 95.3 ± 5.7 | 411 720 |
| GRU bidireccional, 2 capas | 0.651 ± 0.012 | 0.328 ± 0.017 | 88.2 ± 3.9 | 642 120 |

1. **La GRU bidireccional es la mejor elección**, y es la que justificamos en el diseño. La LSTM, con más
   parámetros, rinde peor con el mismo presupuesto de 40 épocas: aprende más lento.
2. **Avisar en vivo cuesta.** Una GRU causal, que permitiría avisar nota por nota, pierde 0.037 de F1 macro,
   0.07 de F1 de avisos y 14 ms de precisión. Por eso es razonable avisar al terminar cada ventana de 2 s.
3. **La memoria importa sobre todo para la desviación:** el MLP mide la desviación un 50 % peor (131
   contra 88 ms). Confirma lo visto en E00.
4. Dos capas no ayudan con 12 grabaciones: más profundidad sin más datos no rinde.

### E03 — Tasa de aprendizaje × tamaño oculto

Tabla: [`resultados/E03_hiperparametros.md`](resultados/E03_hiperparametros.md). 2 semillas por celda.
F1 macro (F1 de avisos entre paréntesis):

| lr \ oculto | 64 | 128 | 256 |
|---|---|---|---|
| 3e-4 | 0.416 (0.094) | 0.673 (0.319) | 0.745 (0.431) |
| **1e-3** | 0.670 (0.338) | 0.724 (0.400) | **0.784 (0.438)** |
| 3e-3 | 0.686 (0.321) | 0.746 (0.379) | 0.777 (**0.462**) |

1. **Más unidades ayudan siempre:** 256 > 128 > 64 con cualquier lr. Con 256 unidades y lr 1e-3, la GRU
   supera a la regla (0.700 / 0.431) en F1 macro y en avisos.
2. lr 3e-4 es demasiado lenta para 40 épocas; 3e-3 rinde parecido a 1e-3 y algo mejor en avisos, pero es
   menos estable (con 128 unidades, una semilla tuvo su mejor época en la 26).
3. **El entrenamiento está corto:** en casi todas las celdas, la mejor época está entre la 35 y la 40.
4. La desviación en ms sigue entre 84 y 100 ms, por encima de la regla (72 ms).

### E04 — Pérdida: desbalance y peso de la desviación

Tabla: [`resultados/E04_perdida.md`](resultados/E04_perdida.md).

| Variante | F1 macro | F1 omitida | F1 agregada | F1 avisos | MAE desviadas (ms) |
|---|---|---|---|---|---|
| pesos raíz (notebook) | 0.714 ± 0.018 | 0.656 ± 0.019 | 0.565 ± 0.040 | 0.400 ± 0.022 | 88.1 ± 3.7 |
| **sin pesos** | **0.344 ± 0.046** | 0.142 ± 0.130 | **0.000 ± 0.000** | 0.099 ± 0.023 | 95.8 ± 3.1 |
| pesos inversos | 0.716 ± 0.012 | 0.716 ± 0.043 | 0.531 ± 0.018 | 0.328 ± 0.009 | 85.3 ± 2.2 |
| focal γ=2 | 0.725 ± 0.023 | 0.686 ± 0.030 | 0.569 ± 0.038 | 0.393 ± 0.013 | 85.0 ± 3.2 |
| lam_dev = 3 | 0.691 ± 0.013 | 0.650 ± 0.024 | 0.501 ± 0.021 | 0.376 ± 0.042 | 84.2 ± 0.5 |
| lam_dev = 0.3 | **0.746 ± 0.018** | 0.685 ± 0.002 | 0.631 ± 0.052 | 0.396 ± 0.020 | 98.0 ± 2.7 |

1. **Sin pesos de clase la red colapsa:** nunca predice "agregada" (F1 0.000). La ponderación del notebook
   era necesaria.
2. Pesos inversos y pérdida focal rinden como los pesos de raíz, dentro del ruido entre semillas. Los
   inversos suben el recall de omitida pero generan más falsos avisos (F1 de avisos 0.328).
3. **El peso de la desviación es un compromiso:** subirlo (3) mejora poco los ms (88 → 84) y baja el F1;
   bajarlo (0.3) sube el F1 (0.746) y empeora los ms (98). **Ningún peso baja de ~84 ms**: el problema no
   es cuánto pesa la pérdida, sino cómo está formulada la salida de desviación (ver propuestas al final).

### E05 — Cambio de dominio adulto → niño

Tabla: [`resultados/E05_adaptacion_dominio.md`](resultados/E05_adaptacion_dominio.md). Evaluación
siempre con el perfil niño (simulado, D2).

| Entrenamiento | F1 macro | F1 avisos | MAE desviadas (ms) |
|---|---|---|---|
| adulto | 0.544 ± 0.018 | 0.307 ± 0.004 | 64.5 ± 2.5 |
| adulto + aumentos (ruido, ganancia, apagar ramas) | 0.548 ± 0.012 | 0.264 ± 0.008 | 67.9 ± 1.2 |
| **mixto (mitad adulto, mitad niño)** | **0.600 ± 0.029** | 0.294 ± 0.010 | **58.7 ± 4.1** |
| niño (techo) | 0.608 ± 0.019 | 0.257 ± 0.018 | 58.9 ± 4.0 |
| regla | 0.613 | 0.297 | 78.2 |

1. **El cambio de dominio duele:** la misma GRU pasa de 0.714 (evaluada en adulto, E01) a 0.544 en niño.
2. **Los aumentos genéricos no lo compensan** (0.548). **Mezclar datos parecidos al dominio de destino sí:**
   el entrenamiento mixto llega a 0.600, casi el techo (0.608).
3. La regla resiste mejor el cambio (0.613) porque no aprendió supuestos del dominio adulto. La GRU solo
   la iguala cuando ve datos de niño.
4. **Implicación para el proyecto:** PianoVAM (adultos) no basta. Hacen falta grabaciones de estudiantes,
   aunque sean pocas, para mezclarlas en el entrenamiento (pendiente 9). Recordatorio: el perfil niño es
   una suposición, no una medición.

### E06 — Desfase audio/video

Tabla: [`resultados/E06_sincronizacion.md`](resultados/E06_sincronizacion.md). Desfase fijo de 80 ms (2 pasos)
del video respecto al audio en valid.

| Variante | F1 macro | F1 avisos | MAE desviadas (ms) |
|---|---|---|---|
| sincronizado | 0.714 ± 0.018 | 0.400 ± 0.022 | 88.1 ± 3.7 |
| desfase 80 ms, sin aumento | 0.676 ± 0.017 | 0.281 ± 0.005 | 92.8 ± 1.8 |
| desfase 80 ms, con aumento (desfases aleatorios de ±120 ms) | 0.697 ± 0.021 | 0.310 ± 0.014 | 94.8 ± 3.6 |
| sincronizado, con aumento | 0.721 ± 0.021 | 0.393 ± 0.017 | 94.2 ± 2.6 |
| regla, desfase 80 ms | 0.625 | 0.307 | 71.8 |

1. **Un desfase de 80 ms cuesta 0.04 de F1 macro y 0.12 de F1 de avisos.** Medir el desfase real
   (pendiente 4) antes de confiar en los resultados con PianoVAM no es opcional.
2. **El aumento con desfases aleatorios recupera la mitad de la caída y no cuesta nada con datos
   sincronizados** (0.721 contra 0.714). Se deja activado en el modelo recomendado (E10).
3. **Con desfase, la red supera claramente a la regla** (0.676 contra 0.625). Una regla depende de que las
   señales estén alineadas; la red aprende a tolerar el corrimiento.

### E07 — Cantidad de datos y detector simple

Tabla: [`resultados/E07_cantidad_datos.md`](resultados/E07_cantidad_datos.md).

| Grabaciones de entrenamiento | F1 macro | F1 avisos | MAE desviadas (ms) |
|---|---|---|---|
| 3 | 0.472 ± 0.030 | 0.138 ± 0.011 | 121.7 ± 6.0 |
| 6 (lo previsto para PianoVAM en el notebook) | 0.645 ± 0.019 | 0.297 ± 0.022 | 107.5 ± 4.2 |
| 12 | 0.714 ± 0.018 | 0.400 ± 0.022 | 88.1 ± 3.7 |
| **24** | **0.783 ± 0.011** | **0.483 ± 0.008** | **71.4 ± 6.5** |
| 12, detector simple del notebook | 0.800 ± 0.007 | 0.469 ± 0.029 | 84.8 ± 3.2 |

1. **Más datos es la palanca más grande** y la curva todavía no se aplana: de 12 a 24 grabaciones se gana
   0.07 de F1 macro, y el error en notas desviadas baja a 71 ms, al nivel de la regla (72). Es la única
   variante que alcanza a la regla en ms.
2. **Para PianoVAM, 6 grabaciones de entrenamiento (lo previsto en el notebook) son muy pocas.** Conviene
   procesar las 53 de train, y considerar las 28 de ext-train.
3. **El detector simple infla los resultados en 0.09** (0.800 contra 0.714 con los mismos datos). Evaluar
   con él habría sobrestimado el modelo.

### E08 — Pulso del metrónomo como entrada

Tabla: [`resultados/E08_pulso_metronomo.md`](resultados/E08_pulso_metronomo.md). La rama `pulso` añade 2
valores por paso (el clic e inicio de compás, calculados desde el BPM y el compás de la partitura):
entrada de 266.

| Variante | F1 macro | F1 avisos | MAE desviadas (ms) | F1 macro con el pulso apagado |
|---|---|---|---|---|
| regla | 0.700 | 0.431 | 71.8 | - |
| adulto, sin pulso (264) | 0.714 ± 0.018 | 0.400 ± 0.022 | 88.1 ± 3.7 | - |
| adulto, con pulso (266) | 0.725 ± 0.027 | 0.405 ± 0.059 | 88.8 ± 1.1 | 0.731 |
| niño, sin pulso | 0.608 ± 0.019 | 0.257 ± 0.018 | 58.9 ± 4.0 | - |
| niño, con pulso | 0.608 ± 0.012 | 0.282 ± 0.014 | 62.0 ± 5.2 | 0.611 |

1. **La hipótesis se rechaza: el pulso explícito no ayuda.** Las diferencias quedan dentro de la desviación
   entre semillas, y al apagar el pulso en la evaluación el F1 no baja: la red no lo usa.
2. **La razón:** en modo metrónomo, la partitura ya trae implícita la rejilla del pulso, porque cada nota
   escrita cae exactamente sobre un tiempo o medio tiempo. El clic no le da información nueva.
3. **Decisión:** se mantiene el diseño de 264 entradas. El asistente "se ajusta al ritmo" leyendo el BPM y
   el compás de la partitura para dibujarla en la rejilla y para el reporte (compás y tiempo), no como
   una entrada aparte de la red.

### E09 — Notas reales de PianoVAM (MIDI) con detectores simulados

Tabla: [`resultados/E09_pianovam_midi.md`](resultados/E09_pianovam_midi.md). 6 grabaciones de train y 2 de
valid (splits de `metadata.json`), recortadas a 180 s, perfil de detectores `pianovam` (D7), modo
`desde_tocado`, 40 épocas.

| Variante | F1 macro | F1 avisos | MAE desviadas (ms) |
|---|---|---|---|
| **regla** | **0.602** | 0.304 | **103.6** |
| regla, posprocesado de 3 pasos | 0.602 | 0.221 | 103.6 |
| MLP | 0.538 ± 0.008 | 0.250 ± 0.005 | 174.1 ± 1.0 |
| GRU (128 unidades) | 0.585 ± 0.008 | **0.325 ± 0.006** | 135.4 ± 1.2 |
| GRU, posprocesado de 3 pasos | 0.585 ± 0.008 | 0.237 ± 0.001 | 135.4 ± 1.2 |

1. **Con interpretaciones humanas reales, todo es más difícil** (notas cortas y densas): la regla baja de
   0.700 a 0.602 y la GRU de 0.714 a 0.585.
2. **Con 6 grabaciones, la GRU de 128 unidades no supera a la regla** en F1 macro ni en ms; solo gana un
   poco en avisos. Es coherente con E03 (falta capacidad) y E07 (faltan datos).
3. **Se confirmó la hipótesis del posprocesado:** el mínimo de 3 pasos, que en ejercicios lentos casi
   duplicaba el F1 de avisos, aquí lo empeora (0.325 → 0.237 en la GRU), porque borra notas cortas reales.
   **El posprocesado depende del dominio y hay que elegirlo por separado para PianoVAM y para la clase.**

### E10 — Modelo recomendado contra la regla

Tabla: [`resultados/E10_modelo_recomendado.md`](resultados/E10_modelo_recomendado.md). GRU bidireccional de 256
unidades, lr 1e-3, hasta 80 épocas con parada temprana (paciencia 15), aumento de desfase de ±120 ms y
posprocesado de 3 pasos. 3 semillas.

| Evaluación | Método | F1 macro | F1 avisos | MAE desviadas (ms) | F1 macro sin audio |
|---|---|---|---|---|---|
| adulto | regla | 0.700 | 0.431 | **71.8** | 0.700 |
| adulto | **GRU 256** | **0.787 ± 0.052** | 0.458 ± 0.069 | 83.1 ± 16.1 | 0.548 |
| niño | regla | 0.613 | 0.297 | 78.2 | 0.613 |
| niño | **GRU 256, entrenada mixto** | **0.679 ± 0.016** | **0.346 ± 0.025** | **53.8 ± 6.6** | 0.455 |

1. **En adulto, la GRU supera a la regla con claridad en F1 macro** (+0.087). En avisos la ventaja (+0.027)
   queda dentro del ruido, y la regla sigue siendo mejor en milisegundos.
2. **En el dominio de destino (niño), la GRU entrenada con datos mixtos gana en las tres métricas**, incluida
   la desviación (54 contra 78 ms). Ahí, con más jitter y deriva, una regla fija sufre más que una red
   que aprendió el patrón.
3. **Ahora la red sí usa el audio:** al apagarlo, el F1 cae de 0.787 a 0.548 (en E01 no caía). El aumento de
   desfase hace al video menos confiable para ubicar los inicios, y la red aprende a buscarlos en el
   audio. Es un efecto secundario útil del aumento de datos.
4. **La paciencia de 15 fue corta:** una semilla en adulto se detuvo en la época 33 (mejor época 18) y eso
   explica la desviación alta (±0.052). En `configs/recomendado.yaml` queda en 25.

### E11 — Reformular la salida de desviación

Tabla: [`resultados/E11_salida_desviacion.md`](resultados/E11_salida_desviacion.md). Configuración de E10
(256 unidades, 80 épocas, paciencia 25, aumento de desfase), evaluada en adulto. Diseño 2×2: **formato** de
la salida (regresión con smooth L1, o clasificación en 41 intervalos de 20 ms entre -400 y +400 ms con
etiqueta suave) × **ancla** (la desviación se etiqueta y se lee en el inicio tocado, o en el inicio escrito
en la partitura). La regla se evalúa con las dos anclas.

**Corrección durante el experimento:** en la primera corrida, con ancla en la partitura, el aviso de desviación
se descartaba si en el paso exacto del inicio escrito se predecía "omitida". Una nota tardía todavía no suena
en ese paso y parece omitida, así que se perdían los avisos de "tarde": la regla daba F1 0.00 en "tarde" y
0.85 en "temprano". Se corrigió (commit `ff3b742`): ahora se descarta solo si se predice "omitida" en la
mayor parte de la duración escrita. Se repitieron las variantes ancladas en la partitura. El F1 por celda y
la MAE salieron idénticos a la primera corrida (el entrenamiento es reproducible); solo cambiaron los
avisos. Las filas viejas quedan en el registro, pero la tabla usa las nuevas.

| Variante | F1 macro | F1 avisos | Aviso tarde / temprano | MAE desviadas (ms) |
|---|---|---|---|---|
| regla, ancla tocada | 0.700 | 0.431 | 0.57 / 0.00 | 71.8 |
| regla, ancla en la partitura | 0.700 | 0.537 | 0.80 / 0.76 | **32.1** |
| regresión, ancla tocada (E10) | 0.813 ± 0.006 | 0.487 ± 0.020 | 0.47 / 0.18 | 77.9 ± 7.0 |
| **regresión, ancla en la partitura** | **0.834 ± 0.004** | 0.640 ± 0.039 | 0.68 / 0.58 | 87.0 ± 10.8 |
| intervalos, ancla tocada | 0.788 ± 0.014 | 0.481 ± 0.007 | 0.42 / 0.11 | 57.9 ± 0.5 |
| intervalos, ancla en la partitura | 0.796 ± 0.001 | 0.638 ± 0.008 | 0.84 / 0.78 | 50.5 ± 8.2 |
| **híbrido: estado de la regresión con ancla en la partitura + ms de la regla** | **0.834 ± 0.004** | **0.722 ± 0.003** | **0.87 / 0.85** | **32.1** |
| híbrido con la red de intervalos | 0.796 ± 0.001 | 0.652 ± 0.010 | 0.87 / 0.83 | 32.1 |

1. **El ancla es lo que más pesa, como se esperaba.** Leer la desviación en el inicio escrito, que la red ve
   exacto en su entrada, sube el F1 de avisos de 0.487 a 0.640 en la red y de 0.431 a 0.537 en la regla.
   La regla mide los ms mucho mejor (72 → 32 ms) porque deja de depender de en qué paso cae el pico de
   audio. Además, la red con ancla en la partitura también mejora el F1 por celda (0.813 → 0.834): la
   etiqueta de desviación, ahora en una posición fija y conocida, es más fácil de aprender y ayuda a la
   red completa.
2. **Los intervalos mejoran los ms de la red** (78 → 58 y 87 → 50 ms) y reparten mejor los avisos entre
   tarde y temprano, pero **cuestan F1 por celda** (-0.02 a -0.04). La cabeza de intervalos tiene 41 veces
   más salidas y compite por la capacidad de la red.
3. **Ni con intervalos la red mide los ms mejor que la regla anclada en la partitura** (50 contra 32 ms).
   Tiene sentido: la regla mide directamente la distancia entre el inicio escrito y el pico de audio, que
   tiene una resolución de 10 ms antes de llevarse a la rejilla. La red, en cambio, estima la distancia a
   partir de una rejilla de 40 ms.
4. **La mejor combinación es el híbrido:** la red decide *qué pasó* con cada nota (correcta, omitida o
   agregada, donde le gana con claridad a la regla) y una medición explícita decide *cuántos ms*. Logra F1
   macro 0.834, F1 de avisos 0.722 y 32 ms. Frente al modelo recomendado de E10 (0.787 / 0.458 / 83 ms), es
   la mayor mejora de toda la bitácora. **Lección: aprender el juicio, medir lo que se puede medir.**
5. Limitaciones: valid en adulto y con datos sintéticos. El híbrido depende de que el audio marque bien los
   inicios; con un desfase audio/video sin corregir (E06), la medición de ms se correría. Falta probarlo en
   el perfil niño y con PianoVAM (`pianovam_midi`).

### E12 — El híbrido en el perfil niño

Tabla: [`resultados/E12_hibrido_nino.md`](resultados/E12_hibrido_nino.md). Configuración de E11, entrenamiento
mixto (adulto y niño) y evaluación con el perfil niño (simulado, D2). 3 semillas.

| Variante | F1 macro | F1 avisos | Aviso tarde / temprano | MAE desviadas (ms) |
|---|---|---|---|---|
| regla, ancla tocada | 0.613 | 0.297 | 0.27 / 0.00 | 78.2 |
| regla, ancla en la partitura | 0.613 | 0.402 | 0.55 / 0.59 | **39.5** |
| red, ancla tocada (como E10) | 0.686 ± 0.005 | 0.344 ± 0.005 | 0.16 / 0.24 | 51.4 ± 3.4 |
| red, ancla en la partitura | **0.714 ± 0.012** | 0.491 ± 0.028 | 0.55 / 0.51 | 82.6 ± 4.8 |
| **híbrido** (red con ancla en la partitura + ms de la regla) | **0.714 ± 0.012** | **0.554 ± 0.017** | **0.63 / 0.73** | **39.5** |

1. **En el dominio de destino, el híbrido vuelve a ser lo mejor:** frente al modelo de E10 sube el F1 macro
   (0.686 → 0.714), el F1 de avisos (0.344 → 0.554) y la precisión en ms (51 → 39 ms).
2. **La hipótesis se cumplió en parte:** la medición de la regla empeora en niño (32 ms en adulto → 39 ms),
   por el audio más débil, pero sigue siendo mejor que la de la red. El híbrido no pierde su ventaja en ms.
3. Igual que en adulto, la red con ancla en la partitura mejora el F1 pero mide peor los ms que la red con
   ancla tocada (83 contra 51 ms). Por eso conviene que los ms los mida la regla.

### E13 — El híbrido con notas reales de PianoVAM

Tabla: [`resultados/E13_hibrido_pianovam.md`](resultados/E13_hibrido_pianovam.md). Fuente `pianovam_midi`
(notas reales, detectores simulados con el perfil `pianovam`), modo `desde_tocado`, 6 grabaciones de
train y 2 de valid de 180 s, posprocesado de 1 paso, red de 256 unidades y 80 épocas. 3 semillas.

| Variante | F1 macro | F1 avisos | Aviso tarde / temprano | MAE desviadas (ms) |
|---|---|---|---|---|
| regla, ancla tocada (como E09) | 0.602 | 0.304 | 0.17 / 0.01 | 103.6 |
| regla, ancla en la partitura | 0.602 | 0.307 | 0.14 / 0.08 | **66.2** |
| **red, ancla tocada** | **0.638 ± 0.010** | 0.407 ± 0.008 | 0.31 / 0.30 | 110.8 ± 1.8 |
| red, ancla en la partitura | 0.593 ± 0.010 | 0.369 ± 0.038 | 0.32 / 0.31 | 136.9 ± 16.8 |
| **híbrido** (red con ancla en la partitura + ms de la regla) | 0.593 ± 0.010 | **0.476 ± 0.018** | **0.61 / 0.72** | **66.2** |

1. **Con capacidad y entrenamiento suficientes, la red supera a la regla con notas reales:** 0.638 contra
   0.602 de F1 macro. En E09, con 128 unidades y 40 épocas, no lo lograba (0.585). Confirma E03.
2. **Aquí se rechaza la hipótesis del ancla:** con notas reales, la red con ancla en la partitura rinde
   *peor* en F1 macro (0.593 contra 0.638) y es inestable (una semilla se detuvo en la época 50, con su
   mejor época en la 25). Posible causa: las notas de PianoVAM son cortas (2 a 4 pasos) y densas, así que
   el inicio escrito de una nota desviada cae a menudo encima de otra nota de la misma tecla, y la etiqueta
   en esa posición es ambigua. En los ejercicios lentos (E11, E12) eso casi no pasa.
3. **Aun así, el híbrido es el mejor en lo que ve el estudiante:** F1 de avisos 0.476 contra 0.407, y 66 ms
   contra 111. La regla sola no lo logra: en notas cortas y tardías, el tramo escrito queda casi todo sin
   tocar y la regla lo da por "omitida", así que pierde el aviso de "tarde" (F1 0.14). **El juicio de la red
   hace falta para que la medición de la regla sirva.**
4. **Siguiente paso concreto:** un híbrido que tome el *estado* de la red con ancla tocada (mejor F1 en
   PianoVAM) y los *ms* de la regla en el inicio escrito. Hoy el híbrido usa el estado de la red con ancla en
   la partitura. Es un cambio de evaluación y no requiere reentrenar.

### Híbrido A contra híbrido B (E11-E13, red con ancla tocada)

E13 sugirió que en PianoVAM conviene tomar el estado de la red con **ancla tocada**. Se agregó la evaluación
del híbrido para cualquier red (commit `13b1882`): **estado de la red + ms de la regla en el inicio escrito**,
siempre contra etiquetas ancladas en la partitura. Para una red entrenada con ancla tocada se arma un valid
con las mismas entradas y los mismos errores sorteados; solo cambia dónde se anota la desviación (hay una
prueba que lo verifica). Se volvió a entrenar la variante `regresion_tocado` de E11, E12 y E13 para obtener
esas columnas.

- **Híbrido A:** estado de la red con ancla en la partitura + ms de la regla. Es el de E11 a E13.
- **Híbrido B:** estado de la red con ancla tocada + ms de la regla.

**Reproducibilidad:** en niño y en PianoVAM los números de la red salieron idénticos a la primera corrida.
En adulto difieren muy poco (F1 macro 0.813 → 0.814, avisos 0.487 → 0.479). Esta vez se corrió con 1 hilo
en lugar de 2, y eso cambia el orden de las sumas en la CPU. La diferencia queda dentro del ruido entre
semillas.

| Dominio | Híbrido | F1 macro (estado) | F1 avisos | Aviso tarde / temprano | MAE desviadas (ms) |
|---|---|---|---|---|---|
| adulto (E11) | **A** | **0.834 ± 0.004** | **0.722 ± 0.003** | 0.87 / 0.85 | 32.1 |
| adulto (E11) | B | 0.814 ± 0.008 | 0.681 ± 0.009 | 0.84 / 0.82 | 32.1 |
| niño (E12) | **A** | **0.714 ± 0.012** | 0.554 ± 0.017 | 0.63 / 0.73 | 39.5 |
| niño (E12) | B | 0.686 ± 0.005 | 0.562 ± 0.011 | 0.63 / 0.74 | 39.5 |
| PianoVAM (E13) | A | 0.593 ± 0.010 | 0.476 ± 0.018 | 0.61 / 0.72 | 66.2 |
| PianoVAM (E13) | **B** | **0.638 ± 0.010** | **0.512 ± 0.037** | 0.55 / 0.65 | 66.2 |

1. **El ancla para entrenar la red depende del dominio.** En ejercicios con metrónomo (adulto y niño) gana A:
   mejor F1 macro y, en adulto, mejores avisos. En niño, los avisos de A y B empatan dentro del ruido. Con
   notas reales de PianoVAM gana B: +0.045 de F1 macro y +0.036 de F1 de avisos, aunque con más variación
   entre semillas (±0.037).
2. **Los ms no cambian** (los mide la regla en los dos). Lo que decide entre A y B es qué tan bien juzga la red
   el estado de cada nota en ese dominio.
3. **Decisión para el proyecto:** el dominio de destino son ejercicios con metrónomo (niños en clase), así que
   **el recomendado es el híbrido A** (`modelo.ancla_dev: partitura`). Para entrenar o evaluar con PianoVAM
   (`pianovam_midi` o `pianovam`), usar el híbrido B (`modelo.ancla_dev: tocado`).

### Reporte para el estudiante (híbrido) y lo que mostró la demo

`reporte.reporte_hibrido` y `texto_reporte` (commit `f769814`) llevan el híbrido A al texto que ve el
estudiante: un resumen (bien, no tocadas, de más, fuera de tiempo) y los avisos agrupados por compás, con el
BPM y el compás de la partitura. Usa la misma función que el F1 de avisos, así que lo que ve el estudiante es
exactamente lo que se mide. Ejemplo completo: [`ejemplo_reporte.md`](ejemplo_reporte.md)
(`python scripts/demo_reporte.py`; perfil niño, modelo de demo con 12 grabaciones y 40 épocas, F1 macro 0.654).

**En ese ejercicio:** 72 avisos del asistente contra 37 errores reales. Coinciden 28 (recall 0.76,
precisión 0.39, F1 0.51). Los ms de las notas desviadas salen cerca de los reales (175 → 160 ms, 258 → 240 ms).

**El problema que mostró la demo: la misma nota se avisa varias veces.**
- Una nota adelantada aparece como "se tocó pero no está en la partitura" (el pedazo tocado antes del
  inicio escrito) **y además** como "N ms antes de tiempo".
- Una nota con bordes inestables aparece como "no se tocó" en varios pedazos (Si4 en el compás 8: tres
  avisos para una nota que en realidad solo se adelantó 69 ms).

Hoy los avisos de omitida y agregada salen de los *tramos* que predice la red, celda por celda. El F1 de
avisos ya penaliza esto, así que no cambia ninguna conclusión anterior, pero para el estudiante es ruido.

**Propuesta (hecha en E14):** avisos **por nota escrita**. Cada nota de la partitura recibe como mucho
un aviso: "no se tocó" si la red predice omitida en la mayor parte de su duración escrita; si no, "N ms
tarde/antes" con la medición de la regla. Un tramo "de más" no se avisa si empieza cerca de una nota escrita
de la misma tecla que sí se tocó, porque es esa nota desplazada. Hay que medir si sube el F1 de avisos
(sobre todo la precisión) en E11 y E12 antes de adoptarlo.

### E14 — Avisos por nota escrita

Respuesta al problema que mostró la demo del reporte (la misma nota avisada varias veces). Commit
`f07dabd`: `metricas.avisos_por_nota`. Cada nota escrita recibe como mucho un aviso: "no se tocó" si se
predice omitida en la mayor parte de su duración escrita; si no, "N ms tarde/antes" con la medición de la
regla. Los tramos "de más" de una misma tecla separados por 2 pasos o menos se unen, y se descartan si caen
a 320 ms o menos de una nota escrita de esa tecla que sí se tocó (es la misma nota desplazada). Se volvió a
correr el mejor híbrido de cada dominio y la regla con ancla en la partitura; en la misma corrida se
calculan los avisos por tramos (como antes) y por nota. 3 semillas.

| Dominio | Método | F1 avisos: tramos → **por nota** | Precisión | Recall | F1 aviso omitida | F1 aviso de más |
|---|---|---|---|---|---|---|
| adulto (E11) | híbrido A | 0.707 → **0.836** (±0.027) | 0.596 → 0.821 | 0.871 → 0.852 | 0.58 → 0.85 | 0.72 → 0.81 |
| adulto (E11) | regla | 0.537 → 0.739 | 0.393 → 0.671 | 0.847 → 0.823 | | |
| niño (E12) | híbrido A | 0.554 → **0.698** (±0.020) | 0.468 → 0.698 | 0.680 → 0.698 | 0.46 → 0.77 | 0.47 → 0.63 |
| niño (E12) | regla | 0.402 → 0.555 | 0.289 → 0.488 | 0.659 → 0.643 | | |
| PianoVAM (E13) | híbrido B | 0.512 → **0.587** (±0.033) | 0.433 → 0.604 | 0.629 → 0.572 | 0.56 → 0.65 | 0.40 → 0.49 |
| PianoVAM (E13) | regla | 0.307 → 0.356 | 0.211 → 0.276 | 0.562 → 0.499 | | |

1. **Se confirma la hipótesis: avisar una vez por nota escrita sube mucho la precisión** (adulto
   0.60 → 0.82, niño 0.47 → 0.70), y el recall casi no cambia. Es la mayor mejora en lo que ve el estudiante
   desde E11, y no requiere reentrenar.
2. Mejora sobre todo "no se tocó" (adulto 0.58 → 0.85; niño 0.46 → 0.77), que era el aviso que más se
   repartía en pedazos.
3. En PianoVAM la mejora es menor (+0.075) y el recall baja algo (0.63 → 0.57). Con notas cortas y densas,
   la regla de "a 320 ms de una nota de la misma tecla" descarta a veces notas de más que eran reales.
4. La regla también mejora con el mismo cambio, pero el híbrido le sigue ganando en los tres dominios
   (adulto +0.10, niño +0.14, PianoVAM +0.23).
5. **Decisión:** el reporte para el estudiante usa los avisos por nota. Las métricas de E00 a E13 se mantienen
   por tramos para poder comparar entre sí; las nuevas columnas son `valid_hibrido_nota_*` y `valid_nota_*`.

### E15 — Partituras reales de iniciación

Tabla: [`resultados/E15_partituras_reales.md`](resultados/E15_partituras_reales.md). Evaluación siempre con
partituras reales de obras no vistas (16 tramos de 11 obras), perfil niño, híbrido A, 24 tramos de
entrenamiento, 256 unidades y 80 épocas. 3 semillas. Las filas de la regla citan el commit `7f88694`; se
corrieron con un commit previo (`bb37f7d`) del mismo código, que se rehízo para sacar un enlace simbólico
a los datos.

| Entrenamiento | F1 macro | F1 omitida | F1 agregada | F1 avisos por nota (híbrido) | Precisión / recall | MAE desviadas: red → híbrido (ms) |
|---|---|---|---|---|---|---|
| regla (sin entrenar) | 0.598 | 0.437 | 0.477 | 0.445 | | 61.7 |
| ejercicios **generados** (como E00-E14) | 0.641 ± 0.002 | 0.518 ± 0.030 | 0.553 ± 0.026 | 0.556 ± 0.006 | 0.65 / 0.49 | 79.5 → 61.7 |
| mitad generados, mitad reales | 0.741 ± 0.007 | 0.663 ± 0.009 | 0.657 ± 0.014 | 0.600 ± 0.010 | 0.67 / 0.54 | 69.5 → 61.7 |
| **partituras reales** | **0.765 ± 0.002** | **0.691 ± 0.010** | **0.695 ± 0.013** | **0.622 ± 0.001** | 0.70 / 0.56 | 61.5 → 61.7 |

1. **Se confirma la hipótesis: el generador de melodías no representa a las partituras reales.** El modelo
   entrenado con ejercicios generados cae a 0.641 de F1 macro cuando se evalúa con obras reales, apenas por
   encima de la regla (0.598). Entrenado con partituras reales llega a **0.765** (+0.124, unas 60
   desviaciones estándar) y mejora todos los avisos.
2. **Mezclar queda en medio** (0.741): a igual número de tramos, cada tramo generado reemplaza a uno real.
   Para el dominio de destino conviene entrenar con partituras reales.
3. Con partituras reales, la red ya mide los ms igual que la regla (61.5 contra 61.7 ms): en este dominio el
   híbrido no aporta en ms, aunque tampoco quita.
4. Las mejores épocas siguen cerca de la 80 (72-80): con más épocas, y con los 112 tramos de train en lugar
   de 24 (E07), probablemente mejore.
5. **Para la defensa:** es el primer resultado con datos de iniciación reales, no inventados. Cambia la
   recomendación: entrenar con partituras reales (`datos.fuente: partituras`).

### E16 — MAESTRO como segundo dataset de interpretaciones reales

Tabla: [`resultados/E16_maestro.md`](resultados/E16_maestro.md). Evaluación siempre en PianoVAM valid
(2 grabaciones de 180 s), híbrido B (ancla tocada), avisos por nota escrita, 256 unidades y 80 épocas.
3 semillas. MAESTRO aporta solo MIDI, con detectores simulados (D9). Las semillas 2 y 3 de `pianovam_12` se
repitieron porque el contenedor se reinició a mitad de la corrida (commit `b243c92`, mismo código).

| Entrenamiento | Grabaciones | F1 macro | F1 omitida | F1 agregada | F1 avisos por nota (híbrido) |
|---|---|---|---|---|---|
| regla (sin entrenar) | - | 0.602 | 0.484 | 0.428 | 0.356 |
| PianoVAM | 6 | 0.638 ± 0.010 | 0.599 ± 0.049 | 0.466 ± 0.012 | 0.587 ± 0.033 |
| **MAESTRO** | 6 | **0.649 ± 0.010** | 0.635 ± 0.011 | 0.450 ± 0.014 | 0.593 ± 0.009 |
| PianoVAM + MAESTRO | 6 + 6 | 0.703 ± 0.006 | 0.701 ± 0.021 | 0.519 ± 0.005 | 0.635 ± 0.005 |
| PianoVAM (control) | 12 | 0.707 ± 0.005 | 0.712 ± 0.017 | 0.522 ± 0.025 | 0.640 ± 0.010 |

1. **Para entrenar, MAESTRO vale tanto como PianoVAM**, aun evaluando en PianoVAM: con 6 grabaciones da 0.649
   contra 0.638 (dentro del ruido). La hipótesis de que rendiría peor por ser repertorio de concurso se
   rechaza: con los detectores simulados, lo que la red aprende (comparar video, audio y partitura) no
   depende tanto del estilo.
2. **La mejora al sumarlo viene de tener más datos, no de que sea distinto:** PianoVAM + MAESTRO (12) da lo
   mismo que PianoVAM con 12 (0.703 contra 0.707, dentro del ruido). Confirma E07: la cantidad de datos es
   la palanca más grande.
3. **Por qué importa igual:** PianoVAM tiene 53 grabaciones de train y MAESTRO 962. MAESTRO es la forma más
   barata de escalar el entrenamiento con interpretaciones humanas reales (solo MIDI, 56 MB).
4. Con 12 grabaciones, la red ya mide los ms mejor que con 6 (96 contra 111 ms), aunque sigue lejos de la
   regla (66 ms); el híbrido usa la medición de la regla.
5. Limitación: el detector simulado se calibró con notas de PianoVAM; con video y audio reales, el estilo
   de MAESTRO podría pesar más. Y su audio nunca se puede usar, porque la CRNN se entrenó con él.

### E17 — Escalar las partituras reales (24 → 56 → 112 tramos)

Tabla: [`resultados/E17_escala_partituras.md`](resultados/E17_escala_partituras.md). Misma evaluación que
E15 (16 tramos de 11 obras no vistas, perfil niño, híbrido A). Primero se corrió en CPU con 2 semillas (unos
37 minutos por corrida con 112 tramos) y después en **Colab con GPU (Tesla T4) con 3 semillas** (unos 7
minutos). La tabla es la de GPU; la de CPU queda en el archivo de resultados.

| Tramos de entrenamiento | F1 macro | F1 omitida | F1 agregada | F1 avisos por nota (híbrido) | Precisión / recall | MAE de la red en notas desviadas |
|---|---|---|---|---|---|---|
| regla (sin entrenar) | 0.598 | 0.437 | 0.477 | 0.445 | | 61.7 ms (la regla) |
| 24 (como E15) | 0.764 ± 0.003 | 0.687 | 0.698 | 0.619 ± 0.008 | 0.69 / 0.56 | 62.8 ms |
| 56 | 0.800 ± 0.004 | 0.742 | 0.743 | 0.640 ± 0.005 | 0.73 / 0.57 | 54.8 ms |
| **112 (todos)** | **0.817 ± 0.001** | **0.768** | **0.762** | **0.649 ± 0.005** | 0.73 / 0.59 | **48.7 ms** |

0. **GPU y CPU dan lo mismo:** todas las diferencias entre la tabla de GPU (torch 2.14.1+cu130) y la de CPU
   (torch 2.15) caen dentro de 0.006 de F1 macro, del orden de la variación entre semillas. Los resultados no
   dependen del hardware, y la GPU es unas 5 veces más rápida.
1. **Rendimientos decrecientes, como se esperaba:** de 24 a 56 tramos se ganan 0.036 de F1 macro, y de 56 a 112
   solo 0.017. Con 61 obras de entrenamiento la curva casi se aplana. Para seguir subiendo harían falta
   obras nuevas (más colecciones de Mutopia) más que más tramos de las mismas.
2. **Con datos suficientes, la red mide los ms mejor que la regla** (49 contra 62 ms con 112 tramos; con 3
   semillas la diferencia es de 13 ms y la desviación entre semillas, de 1.6). Es la primera vez en la bitácora
   que pasa en un dominio con metrónomo. El híbrido A toma los ms de la regla, así que en este punto conviene
   comparar el híbrido con la red sola (avisos por nota con los ms de la red). Queda como siguiente
   experimento.
3. La ganancia en lo que ve el estudiante (F1 de avisos por nota) es menor que en F1 macro (0.619 → 0.649):
   el recall de avisos sigue cerca de 0.58. Los avisos que se escapan son sobre todo desviaciones chicas, de
   50 a 100 ms (ver la demo).

### E18 — Escalar PianoVAM + MAESTRO (12 → 24 → 48 → 96 grabaciones)

Tabla: [`resultados/E18_escala_maestro.md`](resultados/E18_escala_maestro.md). Misma evaluación que E16
(PianoVAM valid, híbrido B, avisos por nota); PianoVAM y MAESTRO en partes iguales. Primero en CPU con 2
semillas y hasta 48 grabaciones (una hora por corrida); después en **Colab con GPU (Tesla T4), 3 semillas y
96 grabaciones** (unos 13 minutos por corrida con 96). La tabla es la de GPU.

| PianoVAM + MAESTRO | F1 macro | F1 omitida | F1 agregada | F1 avisos de la red | F1 avisos por nota (híbrido) | Precisión / recall (híbrido) | MAE de la red en notas desviadas |
|---|---|---|---|---|---|---|---|
| regla (E16) | 0.602 | 0.484 | 0.428 | | 0.356 | | 66.2 ms (la regla) |
| 6 + 6 = 12 (como E16) | 0.702 ± 0.006 | 0.689 | 0.532 | 0.505 | 0.629 ± 0.013 | 0.65 / 0.61 | 97.4 ms |
| 12 + 12 = 24 | 0.733 ± 0.009 | 0.754 | 0.542 | 0.569 | 0.658 ± 0.009 | 0.69 / 0.63 | 86.1 ms |
| 24 + 24 = 48 | 0.756 ± 0.006 | 0.782 | 0.574 | 0.626 | 0.680 ± 0.002 | 0.71 / 0.65 | 76.3 ms |
| **48 + 48 = 96** | **0.780 ± 0.004** | **0.805** | **0.607** | **0.681** | **0.686 ± 0.012** | 0.72 / 0.65 | **67.0 ms** |

0. **GPU y CPU coinciden** en 12, 24 y 48 grabaciones (diferencias de 0.007 de F1 macro como mucho). Entre
   `pv_maestro_12` y las siguientes cambió el commit (`f35cda2` → `06041e3`), pero el cambio solo toca cómo se
   descarga el MIDI de PianoVAM (se reintenta si llega dañado): la huella de la configuración es la misma y no
   cambia los datos.
1. **Con interpretaciones reales, la curva sigue sin aplanarse:** cada vez que se duplican los datos, el F1
   macro sube de forma pareja (+0.031, +0.023, +0.024). Frente a la red de E13 (6 grabaciones de PianoVAM:
   0.638), sube 0.142. A diferencia de las partituras (E17), aquí queda margen: MAESTRO tiene 962
   interpretaciones de train.
2. **"De más" sigue siendo la clase más difícil** en notas reales (0.532 → 0.607). Mejora con datos, pero
   lento.
3. **Con 96 grabaciones, la red parece alcanzar a la regla en los ms** (67.0 contra 66.2 ms), pero **la
   comparación favorece a la red** (corregido el 1/12, ver E20): con ancla tocada, su error se lee en el
   inicio tocado **real**, que en uso nadie le da. La regla, en cambio, encuentra el inicio sola. Lo mismo
   vale para el F1 de avisos de la red (0.681), que además se cuenta sin agrupar por nota y contra otras
   etiquetas: no se puede comparar con el 0.686 del híbrido B. La tendencia sí vale: la red mide mejor
   con más datos (97 → 67 ms en el inicio real).
4. **Qué significa:** E19 y E20 miden la red sola y el híbrido en igualdad de condiciones.

### E19 y E20 — La red sola contra el híbrido, medidos igual

Barridos: [`configs/E19_red_sola_partituras.yaml`](../configs/E19_red_sola_partituras.yaml) y
[`configs/E20_red_sola_pianovam.yaml`](../configs/E20_red_sola_pianovam.yaml). Celdas listas en
`notebooks/Asistente_ritmo.ipynb` (antes `Experimentos_colab.ipynb`). Tabla: `python -m asistente.resumen E19_red_sola_partituras
--columnas red_vs_hibrido`.

**Pregunta.** Si el estudiante viera los ms de la red en lugar de los de la regla, ¿mejoran sus avisos?

**Cómo se mide (lo nuevo).** La misma red entrenada da dos juegos de columnas: `valid_hibrido_nota_*` (el
estado de la red con los ms de la regla) y `valid_red_nota_*` (el estado y los ms de la red). Los dos usan
avisos por nota escrita y las mismas etiquetas (ancladas en el inicio escrito), y **cada uno ubica sus
propios ms**: nadie les dice dónde empezó de verdad la nota. Es como comparar dos cronometristas que miran
la misma carrera sin que nadie les sople el tiempo.

**Hallazgo previo (control en CPU, 12 grabaciones, 1 semilla).** Antes de mandar E20 a Colab se probó la
medición con la red de ancla tocada, la del híbrido B:

| Misma red (ancla tocada, 12 grabaciones) | F1 avisos por nota | Tarde / temprano | Omitida / de más | ms en notas desviadas |
|---|---|---|---|---|
| híbrido B (ms de la regla) | **0.636** | **0.54 / 0.67** | 0.73 / 0.55 | **66** |
| red sola, ms leídos donde ella cree que empezó la nota | 0.473 | 0.20 / 0.24 | 0.73 / 0.55 | 152 |

Con la otra ancla (misma configuración, ancla en la partitura, 1 semilla): F1 macro 0.677 (la de ancla tocada,
0.711); **red sola 0.586** de avisos por nota (tarde / temprano 0.49 / 0.48) y 109 ms; **híbrido A 0.662**
(0.60 / 0.71) y 66 ms. La red sola justa ya está mucho mejor que la reubicada (0.586 contra 0.473), pero
con 12 grabaciones el híbrido sigue ganando. Que el híbrido A supere aquí al B (0.662 contra 0.636) es una
sola semilla: E20 lo dirá con 3.

El híbrido coincide con E18 (0.629-0.638), así que la medición es correcta. El problema está en la red
sola: los avisos de "omitida" y "de más" son idénticos, y todo se pierde en los ms. Para entender por qué
se usó `scripts/diagnostico_reanclado.py`, con una red de 40 épocas y 435 notas desviadas:

- leída en el inicio tocado **real** (como en E13, E16 y E18), la red mide 112 ms;
- leída donde su propio estado dice que empieza la nota, 158 ms (predecir 0 da 178);
- ese inicio predicho cae en el paso exacto solo 44 veces; a 1-3 pasos, 149; a más de 3, 193; y en 49 notas
  no hay ninguno cerca.

**Conclusión: una red con ancla tocada no sabe dónde poner sus ms.** Su cabeza de desviación solo se entrenó
en el paso exacto del inicio tocado, y su estado no ubica ese paso con precisión: en PianoVAM las notas son
cortas y densas. Por eso, en PianoVAM, la red sola justa es la de **ancla en la partitura**, que pone los
ms en el inicio escrito y lo ve en su entrada. En E13 (6 grabaciones) esa red era peor e inestable (137
ms). E20 mide si con 96 y 192 grabaciones eso cambia. `metricas.reanclar_en_partitura` (lo que da la fila
"red sola" de la tabla) se conserva para la red de ancla tocada como referencia, no como candidata.

**Variantes.**
- E19 (partituras, 3 semillas): regla y 112 tramos (ancla en la partitura): red sola contra híbrido A.
- E20 (PianoVAM + MAESTRO, 3 semillas): regla; 96 y 192 grabaciones, cada una con ancla tocada (híbrido B)
  y con ancla en la partitura (red sola justa e híbrido A). Con 192, PianoVAM aporta todo su train +
  ext-train (81, con 8 principiantes) y MAESTRO completa (111): la fuente que no alcanza pasa el faltante a
  la siguiente. No son partes iguales como en E18.

**Hipótesis (escrita antes de correr).**
- E19: la red sola gana un poco, sobre todo en "tarde" y "temprano", porque mide 13 ms mejor que la regla.
  Si la ganancia es menor que la variación entre semillas, conviene quedarse con el híbrido.
- E20: `pv_maestro_96` repite la configuración de E18 (misma huella), así que es el control: su F1 macro
  debería repetir 0.780. La red con ancla en la partitura mejora mucho frente a E13 con más datos, pero
  probablemente no pasa al híbrido B (notas cortas y densas). Con 192 se acerca más.

**Resultados (2/12, Colab con GPU, Tesla T4, 3 semillas).** Tablas completas:
[`resultados/E19_red_sola_partituras.md`](resultados/E19_red_sola_partituras.md) y
[`resultados/E20_red_sola_pianovam.md`](resultados/E20_red_sola_pianovam.md). Columna clave: F1 de avisos por
nota (lo que ve el estudiante), medidos igual.

**Reproducibilidad.** `partituras_112` (E19) y `pv_maestro_96` (E20) tienen la misma configuración que en E17 y
E18, y en la misma GPU dan **exactamente** el mismo F1 macro, semilla por semilla (0.8181, 0.8166, 0.8164 y
0.7792, 0.7762, 0.7840). El código nuevo solo agrega columnas.

E19, partituras reales (16 tramos de 11 obras no vistas, perfil niño):

| Variante | F1 macro | Avisos por nota | Precisión / recall | Tarde / temprano | ms en notas desviadas |
|---|---|---|---|---|---|
| regla | 0.598 | 0.445 | | | 61.7 |
| **híbrido A** (red de 112 tramos + ms de la regla) | 0.817 ± 0.001 | **0.649 ± 0.005** | **0.73** / 0.59 | 0.56 / **0.60** | 61.7 |
| red sola (la misma red, con sus ms) | 0.817 ± 0.001 | 0.638 ± 0.005 | 0.67 / **0.61** | 0.56 / 0.58 | **48.7** |

E20, PianoVAM + MAESTRO (evaluado en PianoVAM valid):

| Grabaciones | Ancla | F1 macro | Red sola | Híbrido | Tarde / temprano (el mejor de la fila) | ms de la red |
|---|---|---|---|---|---|---|
| regla | | 0.602 | | 0.356 (la regla) | | 66.2 (la regla) |
| 96 | tocada (híbrido B, como E18) | **0.780** ± 0.004 | 0.605 ± 0.017 (reubicada) | 0.686 ± 0.012 | 0.50 / 0.70 (híbrido) | 120 (reubicada) |
| 96 | partitura | 0.769 ± 0.008 | **0.734 ± 0.014** | 0.731 ± 0.009 (híbrido A) | 0.70 / 0.71 (red) | 73.3 |
| 192 | tocada (híbrido B) | **0.797** ± 0.006 | 0.620 ± 0.015 (reubicada) | 0.700 ± 0.007 | 0.52 / 0.71 (híbrido) | 116 (reubicada) |
| **192** | **partitura** | 0.783 ± 0.007 | **0.754 ± 0.009** | 0.738 ± 0.009 (híbrido A) | **0.72 / 0.77** (red) | **65.7** |

**Conclusiones.**
1. **Partituras (E19): se rechaza la hipótesis; el híbrido A sigue ganando**, por poco (0.649 contra 0.638,
   unas 2 desviaciones entre semillas). La red mide mejor los ms en las notas que de verdad se desviaron
   (49 contra 62 ms), pero también "ve" desviaciones de 50 ms o más en notas tocadas a tiempo: da más
   avisos falsos (precisión 0.67 contra 0.73). La regla, en una nota a tiempo, encuentra el pico de audio
   justo en el inicio escrito y da casi 0. **Lección:** un error medio menor en las notas desviadas no
   garantiza mejores avisos; también importa no inventar errores. `configs/recomendado.yaml` (híbrido A) se
   mantiene para los ejercicios con metrónomo.
2. **PianoVAM (E20): con 96 grabaciones o más, el ancla en la partitura le gana a la tocada en lo que ve el
   estudiante**, y se invierte la conclusión de E13 (que se sacó con 6 grabaciones): 0.734 contra 0.686 con
   96, y 0.754 contra 0.700 con 192. Con 6 grabaciones la red no tenía datos para aprender el ancla en la
   partitura (en E13 era inestable). Con 96 sí.
3. **Con 192 grabaciones, la red sola es la mejor opción en PianoVAM:** 0.754 de avisos contra 0.738 del
   híbrido A (≈1.7 desviaciones entre semillas: ventaja chica pero constante, las 3 semillas a favor) y
   0.700 del híbrido B. Mide los ms igual que la regla (65.7 contra 66.2) y gana en "tarde" y "temprano".
   Con 96 ya empataba con el híbrido A (0.734 contra 0.731).
4. **El F1 macro y los avisos eligen distinto.** Por F1 macro gana el ancla tocada (0.797 contra 0.783 con
   192: clasifica mejor "de más"), pero en avisos pierde por 0.05. El F1 macro cuenta celdas de 40 ms y el
   aviso cuenta notas, que es lo que lee el estudiante. Para elegir el modelo que se entrega conviene mirar
   los avisos (sección 14 de `CLAUDE.md`).
5. **Se confirma el diagnóstico previo:** la red de ancla tocada, obligada a ubicar sus propios ms, queda
   muy por debajo (0.605 y 0.620; 116-120 ms) aunque tenga 192 grabaciones.
6. **Por qué la red sola gana en PianoVAM y no en partituras (hipótesis, no verificada):** en PianoVAM las
   notas son cortas y densas, y la regla a veces toma el pico de audio de una nota vecina de la misma tecla.
   La red decide con contexto, así que con datos suficientes iguala sus ms y comete menos errores de
   asignación. En los ejercicios lentos, la regla casi no se confunde.

**Recomendación por dominio.**
- Ejercicios con metrónomo (el destino): **híbrido A**, sin cambios (`configs/recomendado.yaml`).
- Interpretaciones densas tipo PianoVAM: **red sola con ancla en la partitura**, entrenada con 192
  grabaciones o más (`configs/E20_red_sola_pianovam.yaml`, variante `pv_maestro_192_partitura`). El
  híbrido A queda a 0.016, y el B ya no se recomienda.
- Pesos guardados en Drive: `resultados/E19_red_sola_partituras/` y `resultados/E20_red_sola_pianovam/`
  (`modelo_e27c234.pt` por semilla).

### E21 — Con la misma red, ¿cómo decidir los avisos? (sin reentrenar)

Configuración: [`configs/E21_avisos_red.yaml`](../configs/E21_avisos_red.yaml). Comando nuevo:
`python -m asistente.reevaluar` carga los pesos guardados en E19 y E20, reconstruye el mismo valid (misma
semilla) y prueba estrategias para decidir los ms y los avisos (`entrenamiento.combinar_ms`). No entrena:
en Colab tarda minutos y no necesita GPU. Tabla: `python -m asistente.resumen E21_avisos_red --columnas
estrategias`.

**Pregunta.** En E19 la red mide mejor que la regla los ms de las notas desviadas (49 contra 62 ms), pero
da más avisos falsos (precisión 0.67 contra 0.73) y pierde con el híbrido A. ¿Se pueden conservar sus ms
sin sus avisos falsos?

**Estrategias** (todas con el estado de la misma red; solo cambia de dónde salen los ms):

| Nombre | ms | Cuándo avisa "tarde" o "temprano" |
|---|---|---|
| `regla` | la regla (el híbrido A) | si la regla ve >= 50 ms |
| `red` | la red (la red sola) | si la red ve >= 50 ms |
| `confirmada` | la red | si la red ve >= 50 ms **y** la regla (el audio) ve >= 50 ms hacia el mismo lado |
| `promedio` | media de las dos | si la media es >= 50 ms |
| `umbral_75`, `umbral_100` | la red | si la red ve >= 75 o >= 100 ms |

Una analogía: dos jueces miran la misma carrera. La red ve mejor cuánto se atrasó un corredor lento,
pero a veces marca falta a uno que llegó a tiempo. `confirmada` solo pita cuando los dos jueces ven la
falta, y anota el tiempo del juez más preciso.

**Hipótesis (escrita antes de correr).** En partituras gana `confirmada`: sube la precisión (corta los
avisos falsos de la red en notas a tiempo) y conserva los ms de la red. Puede perder algo de recall en notas
que la regla no encuentra. `promedio` queda entre la red y la regla. Los umbrales suben la precisión pero
bajan el recall, porque las desviaciones de 50 a 75 ms son justo las que más se escapan (E17). En PianoVAM la
confirmación puede costar más recall, porque ahí la regla se confunde más (notas densas).

**Control:** las filas `regla` y `red` deben repetir los avisos del híbrido y de la red sola de E19 y E20. Lo
comprueba una prueba automática (`test_reevaluar_repite_lo_anotado_al_entrenar`).

**Cuidado con la conclusión:** se elige entre 6 estrategias mirando valid y se reporta en valid. El sesgo es
leve, pero la confirmación final va en test, al cierre del hito.

**Control en CPU (2/12; una red de 24 tramos, 1 semilla; no es la de E19).** La reevaluación repite
exactamente lo anotado al entrenar (híbrido 0.6264, red sola 0.5826, F1 macro 0.7662). Resultados
preliminares:

| Estrategia | Avisos por nota | Precisión | Recall | ms en notas desviadas |
|---|---|---|---|---|
| `regla` (híbrido A) | **0.626** | 0.70 | 0.57 | 61.7 |
| `red` | 0.583 | 0.58 | 0.59 | 61.7 |
| `confirmada` | 0.603 | **0.73** | 0.51 | 83.2 |
| `promedio` | 0.620 | 0.64 | **0.60** | **55.0** |
| `umbral_75` | 0.578 | 0.67 | 0.51 | 75.0 |
| `umbral_100` | 0.549 | 0.71 | 0.45 | 84.1 |

Con 24 tramos la red todavía no mide mejor que la regla (62 ms las dos), así que aquí no hay ms buenos que
conservar. `confirmada` sí corta los avisos falsos (la mejor precisión), pero pierde recall: cuando la regla
no encuentra la desviación, tampoco avisa. Lo que importa es la red de 112 tramos (49 ms), que se evalúa en
Colab.

**Resultados (2/12, Colab con L4, redes de E19 y E20 entrenadas en una T4, 3 semillas).** Tabla completa:
[`resultados/E21_avisos_red.md`](resultados/E21_avisos_red.md).

*Control:* con la red de partituras, `regla` y `red` repiten **exactamente** los avisos de E19, semilla por
semilla. En PianoVAM difieren en 0.001 como mucho: la L4 da decimales mínimamente distintos a la T4 y
cambian unas pocas celdas. (Desde aquí la reevaluación anota también el dispositivo y la GPU.)

F1 de avisos por nota (media ± desviación entre 3 semillas):

| Estrategia | Partituras (112 tramos) | PianoVAM, 96 grabaciones | PianoVAM, 192 grabaciones |
|---|---|---|---|
| `regla` (híbrido A) | 0.649 ± 0.005 | 0.731 ± 0.009 | 0.739 ± 0.010 |
| `red` (red sola) | 0.638 ± 0.005 | 0.735 ± 0.013 | **0.755 ± 0.009** |
| `confirmada` | 0.634 ± 0.006 | 0.725 ± 0.013 | 0.742 ± 0.009 |
| **`promedio`** | **0.656 ± 0.002** | **0.741 ± 0.009** | 0.752 ± 0.011 |
| `umbral_75` | 0.622 ± 0.008 | 0.731 ± 0.012 | 0.752 ± 0.009 |
| `umbral_100` | 0.581 ± 0.009 | 0.713 ± 0.009 | 0.731 ± 0.010 |

ms en notas desviadas:

| Estrategia | Partituras | PianoVAM 96 | PianoVAM 192 |
|---|---|---|---|
| `regla` | 61.7 | 66.2 | 66.2 |
| `red` | 48.7 | 73.3 | 65.7 |
| **`promedio`** | **48.8** | **63.3** | **59.4** |

**Conclusiones.**
1. **Se rechaza la hipótesis: `confirmada` no gana.** Sí corta los avisos falsos (la mejor precisión en los
   tres casos: 0.78, 0.80, 0.81), pero pierde demasiado recall (0.53 en partituras): para avisar necesita que
   la regla **también** vea la desviación, así que hereda todo lo que la regla no ve. Pedir que dos jueces
   coincidan reduce las faltas mal pitadas, pero también las que solo uno vio.
2. **`promedio` es la estrategia más estable:** es la mejor en partituras y en PianoVAM con 96, y empata
   con la red sola en PianoVAM con 192 (0.752 contra 0.755, dentro de la variación). Supera a `regla` (el
   híbrido) en **las 9** combinaciones de dominio y semilla (+0.004 a +0.015), y da los menores ms en los
   tres casos (48.8, 63.3 y 59.4 ms).
3. **Por qué funciona (explicación):** la red y la regla se equivocan de formas distintas. La red ve bien
   cuánto se atrasó una nota lenta, pero a veces inventa 50-60 ms en una nota a tiempo. La regla da casi 0
   en las notas a tiempo, pero a veces toma el pico de una nota vecina. Al promediar, los errores que no
   coinciden se compensan: una nota a tiempo con 60 ms de la red y 0 de la regla queda en 30 ms, sin aviso.
   Es el mismo principio de promediar varios cronómetros (en clase se le suele llamar *ensamble*).
4. **Subir el umbral de la red no ayuda** en partituras (0.622 y 0.581): las desviaciones de 50 a 100 ms
   son reales y frecuentes, así que exigir más solo pierde recall.
5. **La ganancia en partituras es chica** (0.656 contra 0.649: +0.007, a favor en las 3 semillas). Es más
   clara en ms (49 contra 62). Se eligió entre 6 opciones mirando valid: hay que confirmarla en test al
   cierre del hito.

**Recomendación.** Para el reporte del estudiante: estado de la red + **ms promediados** de la red y la regla
(`combinar_ms(..., "promedio")`), en los dos dominios. **Hecho (2/12):** `reporte.reporte_hibrido` usa el
promedio por defecto (recibe los ms de la red en `dev_red`; `ms="regla"` deja el híbrido de antes), y una
prueba comprueba que da los mismos avisos que la evaluación de E21.

**Matiz: el promedio ayuda cuando la red ya mide bien.** Con una red chica (24 tramos), la regla sigue
ganando por poco: 0.626 contra 0.620 en el control de CPU, y en el tramo de la primera demo (24 tramos y 40
épocas) F1 0.61 con la regla contra 0.60 con el promedio. Promediar con un cronómetro malo no mejora. Por eso
el modelo que se entregue debe ser el de 112 tramos (o el de 96 o más grabaciones en PianoVAM).

**Demo con la red que se entregaría (2/12, Colab, sin reentrenar).** `docs/ejemplo_reporte.md` ahora usa la
red de 112 tramos de E19 (semilla 1) con los ms promediados, en el mismo tramo de Schumann (Op. 68 n.º 10,
valid, perfil niño). Frente a la red de 24 tramos: precisión 0.66 → **0.77**, F1 0.60 → **0.66** (74 avisos;
57 coinciden con los 99 errores reales). En este tramo el promedio y la regla empatan (F1 0.66); la regla da
menos avisos (65) y más precisión (0.83). Es un solo tramo: la comparación confiable es la de E21. Al leer
el reporte aparecen tres patrones (contados a mano sobre las dos listas):
1. **Lo que se escapa son sobre todo desviaciones chicas:** de 27 desviaciones reales sin aviso, 15 son de
   100 ms o menos (la mitad, de 50 a 65 ms), y 13 notas no tocadas pasan sin aviso. Coincide con E17.
2. **Las notas muy desviadas se leen como "no se tocó":** Sol4 tocado 280 ms antes (compás 4) y La4 273 ms
   antes (compás 6) salen como no tocadas. Con 270 ms o más, la nota cae casi fuera de su tramo escrito y
   cerca del radio de búsqueda (320 ms). Para el estudiante el aviso sigue siendo útil (algo pasó con esa
   nota), pero el tipo es incorrecto.
3. **Notas repetidas de la misma tecla se confunden:** Mi4 escrito en el tiempo 4.5 y tocado 98 ms antes se
   atribuye al Mi4 del tiempo 4 ("120 ms tarde"). Es el problema de asignación que ya se vio en PianoVAM.

### E22 — Nota muy desviada en vez de "no se tocó" (sin reentrenar)

Configuración: [`configs/E22_muy_desviadas.yaml`](../configs/E22_muy_desviadas.yaml). Código:
`metricas.reubicar_omitidas`, usado por la reevaluación (`reubicar:` en cada estrategia) y por el reporte
(`reporte_hibrido(..., reubicar=)`). Tabla: `python -m asistente.resumen E22_muy_desviadas --columnas reubicar`.

**De dónde sale.** En la demo del reporte (E21), un Sol4 tocado 280 ms antes y un La4 273 ms antes salían
como "no se tocó". Una nota tan desviada casi no se solapa con su tramo escrito: la red ve el tramo vacío
(omitida) y, a veces, la nota tocada como "de más".

**Qué hace.** Para cada nota escrita que la red marca "no se tocó" en la mayor parte de su duración:
- **estricta:** si la regla encontró un pico de audio de esa tecla cerca del inicio escrito (a 320 ms o
  menos) **y** la red ve una nota "de más" de esa tecla al lado;
- **amplia:** basta el pico de audio;

entonces se avisa como "tarde" o "temprano" con los ms de la regla, y la nota "de más" de al lado deja de
avisarse (es la misma nota, tocada lejos). En el texto, desde 200 ms se agrega "(muy desviada)".

**Diagnóstico (2/12, CPU; red de 24 tramos con la configuración de E19, valid de partituras).** De las notas
que la red marcó "no se tocó":

| Qué pasó de verdad | Notas | Con pico de audio | Con pico y "de más" al lado |
|---|---|---|---|
| desviada >= 150 ms | 32 | 23 | **15** |
| desviada 50-150 ms | 7 | 5 | 2 |
| no se tocó (de verdad) | 167 | 6 | **0** |
| tocada a tiempo (error de la red) | 42 | 12 | **0** |

En la misma red (1 semilla), F1 de avisos por nota con los ms promediados:

| | Avisos | Precisión | Recall | No se tocó | De más | Tarde | Antes |
|---|---|---|---|---|---|---|---|
| promedio (E21) | 0.620 | 0.64 | 0.60 | 0.606 | 0.738 | 0.558 | 0.594 |
| + estricta | 0.632 | 0.66 | 0.61 | 0.623 | 0.746 | 0.583 | 0.596 |
| + amplia | **0.643** | 0.67 | 0.62 | **0.643** | 0.746 | **0.599** | 0.604 |

Sube incluso el F1 de "no se tocó": se quitan avisos falsos de notas que sí se tocaron, aunque lejos.

**Cuidado:** la condición se diseñó mirando este mismo valid. E22 la prueba con otras redes (las de 112
tramos y las de PianoVAM, 3 semillas). Mientras tanto, el reporte usa la **estricta** (en el diagnóstico no
cambió ninguna nota mal).

**Hipótesis (escrita antes de correr E22).** En partituras ganan las dos, más la amplia. En PianoVAM, con
notas densas y picos de notas vecinas de la misma tecla, la amplia puede convertir omitidas reales y quedar
por debajo de la estricta.

**Resultados (2/12, Colab en CPU, redes de E19 y E20, 3 semillas).** Tabla completa:
[`resultados/E22_muy_desviadas.md`](resultados/E22_muy_desviadas.md).

| F1 de avisos por nota | Partituras (112 tramos) | PianoVAM, 96 grabaciones | PianoVAM, 192 grabaciones |
|---|---|---|---|
| promedio (E21) | 0.656 ± 0.002 | 0.741 ± 0.010 | 0.752 ± 0.011 |
| + estricta | 0.664 ± 0.004 | 0.793 ± 0.010 | 0.806 ± 0.009 |
| **+ amplia** | **0.680 ± 0.006** | **0.811 ± 0.008** | **0.816 ± 0.006** |
| precisión / recall con la amplia | 0.74 / 0.63 (antes 0.71 / 0.61) | 0.87 / 0.76 (antes 0.78 / 0.71) | 0.87 / 0.77 (antes 0.78 / 0.72) |

1. **La amplia gana en las 9 combinaciones de dominio y semilla**, y la estricta en las 9 también (frente
   al promedio de E21). Mejoras de la amplia: +0.020 a +0.027 en partituras, +0.060 a +0.074 en PianoVAM.
   Suben la precisión y el recall a la vez, y bajan un poco los ms (PianoVAM 96: 63.3 → 60.9 ms).
2. **Se rechaza la hipótesis sobre PianoVAM:** se esperaba que la amplia se equivocara más ahí (picos de
   notas vecinas), y es justo donde más gana. Explicación probable (no verificada): las notas de PianoVAM
   son cortas (2 a 4 pasos, 80-160 ms), así que una desviación de 100 ms ya saca la nota de su tramo escrito
   y la red la marca "no se tocó". En los ejercicios lentos solo pasa con desviaciones de 250 ms o más.
3. **El diagnóstico se confirma fuera de donde se diseñó:** la condición se pensó con una red de 24 tramos y
   ese mismo valid, y funciona igual o mejor con las redes de 112 tramos y en otro dominio.
4. **Quedan sin medir** los F1 de "no se tocó" y "de más" por separado: la reevaluación no los anotaba
   (corregido; aparecerán en la próxima corrida). En el diagnóstico con la red de 24 tramos, los dos subían.
5. **E21 se volvió a correr dos veces** (en una L4 y en CPU): la de CPU repite exactamente los números de la
   T4, y la L4 se aparta en 0.001 como mucho. Solo cambian decimales mínimos de la salida de la red.

**Decisión:** el reporte usa la **amplia** por defecto (`reporte_hibrido(..., reubicar="amplia")`). Con todo lo
de E21 y E22, en las mismas redes y sin reentrenar, los avisos por nota pasaron de 0.649 a 0.680 en
partituras y de 0.731 a 0.811 en PianoVAM con 96 grabaciones (frente al híbrido A). Elegido en valid:
confirmar en test al cierre del hito.

**La demo, con la amplia (2/12, Colab).** `docs/ejemplo_reporte.md` (red de 112 tramos, mismo tramo de
Schumann): el La4 del compás 6, tocado 273 ms antes, pasa de "no se tocó" a "320 ms antes de tiempo (muy
desviada)": tipo correcto, con 47 ms de más (la regla lo midió en el borde de su búsqueda, 320 ms). El Sol4
del compás 4 (280 ms antes) sigue como "no se tocó": la amplia solo actúa si el audio encuentra la tecla cerca,
y aquí probablemente el detector de audio simulado no dio pico (no verificado). En el tramo, F1 0.66 → 0.67.
Con la estricta la demo no había cambiado: la red no marcó una nota "de más" al lado de esas notas.

### E23 — Notas repetidas de la misma tecla (sin reentrenar)

Configuración: [`configs/E23_notas_repetidas.yaml`](../configs/E23_notas_repetidas.yaml). Código:
`metricas.regla_emparejada` y `metricas.aplicar_emparejamiento`, usados por la reevaluación
(`emparejar:` en cada estrategia) y por el reporte (`reporte_hibrido(..., emparejar=)`). Tabla:
`python -m asistente.resumen E23_notas_repetidas --columnas emparejar`.

**El problema.** La regla mide cada nota escrita por separado, con el golpe de audio más cercano de su tecla
(a 320 ms o menos). Si hay dos notas escritas de la misma tecla cerca y solo una se tocó, o el detector
perdió un golpe, **las dos usan el mismo golpe**, y una recibe ms prestados. Es como si dos alumnos firmaran
la asistencia con la misma firma.

**La solución.** Emparejar uno a uno: cada golpe explica una sola nota escrita de su tecla, eligiendo las
parejas que dan la menor distancia total. Como en el tiempo las parejas no se cruzan, se resuelve con una
tabla, igual que al alinear dos listas ordenadas (programación dinámica; `metricas._emparejar_1d`). Solo
cambia algo en las notas en **conflicto**, las que comparten su golpe más cercano con otra nota escrita.

**Diagnóstico (2/12, CPU; red de 24 tramos, valid de partituras).** 57 notas escritas en conflicto. De las
26 que se quedan sin golpe al emparejar:

| Qué pasó de verdad | Notas |
|---|---|
| se tocó a tiempo (el detector no vio su golpe) | 10 |
| no se tocó | 9 |
| estaba desviada | 7 |

Quitarles los ms prestados ayuda a 19 de 26: a las tocadas a tiempo y a las no tocadas, que hoy pueden
recibir un aviso de tiempo falso. Marcarlas "no se tocó" se equivocaría en 17, así que se descartó. En las 30
ganadoras con etiqueta de ms, el error casi no cambia (37.6 contra 38.7 ms).

**Variantes.** `perdedoras`: las notas sin golpe pierden sus ms (sin aviso de tiempo). `conflictos`: además,
toda nota en conflicto usa solo los ms emparejados, sin la red. Las dos se aplican antes de reubicar las
notas muy desviadas (E22), así una nota sin golpe tampoco se reubica con el golpe de su vecina.

**Controles en CPU (1 semilla, sobre lo mejor de E22: promedio + reubicar amplia).**

| Red (de prueba, no las de Colab) | Notas en conflicto | E22 | + perdedoras | + conflictos |
|---|---|---|---|---|
| partituras, 24 tramos | 57 | 0.643 | 0.645 | 0.646 |
| PianoVAM + MAESTRO, 12 grabaciones, ancla en la partitura | 126 de 3130 | 0.746 | **0.775** | 0.775 |

En PianoVAM sube la precisión (0.79 → 0.84) y el F1 de "tarde" (0.767 → 0.826). En partituras el efecto es
chico, porque en los ejercicios lentos hay pocas notas repetidas pegadas. Las dos variantes empatan: el
reporte usa `perdedoras` por defecto (la más simple).

**Hipótesis para E23 (3 semillas, redes de Colab).** Mejora chica en partituras (+0.002 a +0.005) y clara
en PianoVAM (+0.02 a +0.03); `perdedoras` y `conflictos` empatan.

**Resultados (2/12, Colab en CPU, redes de E19 y E20, 3 semillas).** Tabla completa:
[`resultados/E23_notas_repetidas.md`](resultados/E23_notas_repetidas.md). Se confirma la hipótesis.

| | Partituras (112 tramos) | PianoVAM, 96 grabaciones | PianoVAM, 192 grabaciones |
|---|---|---|---|
| E22 (promedio + reubicar amplia) | 0.680 ± 0.006 | 0.811 ± 0.008 | 0.816 ± 0.006 |
| **+ emparejar perdedoras** | **0.684 ± 0.006** | **0.839 ± 0.008** | **0.844 ± 0.005** |
| + emparejar conflictos | 0.684 ± 0.006 | 0.838 ± 0.008 | 0.843 ± 0.005 |
| precisión con perdedoras | 0.745 (antes 0.736) | 0.907 (antes 0.867) | 0.906 (antes 0.868) |

1. **Mejora en las 9 combinaciones**: +0.003 a +0.004 en partituras y +0.026 a +0.029 en PianoVAM. Lo que más
   sube es la precisión (PianoVAM: 0.87 → 0.91): se van los avisos de tiempo con ms prestados.
2. **Por tipo (PianoVAM, 96 grabaciones):** "tarde" 0.796 → 0.850, "antes" 0.819 → 0.857, "no se tocó" 0.933
   → 0.956 (una nota sin golpe ya no se reubica con el golpe de su vecina). "De más" no cambia (0.686): es
   ahora el tipo de aviso más débil en PianoVAM.
3. `perdedoras` y `conflictos` empatan: se queda `perdedoras` (la más simple), que ya es la del reporte.
4. **Primera vez con los F1 por tipo de E22** (antes no se anotaban): con promedio + reubicar amplia, "no se
   tocó" 0.694 y "de más" 0.805 en partituras; 0.933 y 0.686 en PianoVAM con 96 grabaciones.

**Lo ganado sin reentrenar (E21 a E23), mismas redes, avisos por nota:**

| | Híbrido de E11-E14 | E21 promedio | E22 + reubicar | **E23 + emparejar** |
|---|---|---|---|---|
| Partituras (112 tramos) | 0.649 | 0.656 | 0.680 | **0.684** |
| PianoVAM, 96 grabaciones | 0.731 | 0.741 | 0.811 | **0.839** |
| PianoVAM, 192 grabaciones | 0.738 | 0.752 | 0.816 | **0.844** |

Todo se eligió mirando valid (3 pasos, cada uno con pocas opciones): falta confirmarlo en test al cierre
del hito.

### E24 — Avisos "de más" con respaldo del audio (sin reentrenar)

Configuración: [`configs/E24_avisos_de_mas.yaml`](../configs/E24_avisos_de_mas.yaml). Código:
`metricas.golpes_emparejados` y `metricas.filtrar_agregadas`, usados por la reevaluación (`agregadas:` en
cada estrategia) y por el reporte (`reporte_hibrido(..., agregadas=)`). Tabla: `python -m asistente.resumen
E24_avisos_de_mas --columnas agregadas`.

**Diagnóstico (2/12, CPU; red de PianoVAM de 12 grabaciones con ancla en la partitura, valid, con lo mejor de
E23).** 135 avisos "de más" acertados, 44 falsos y 137 perdidos.

| Por qué se perdió una nota de más real | Notas |
|---|---|
| la red la vio, pero la borró el filtro por distancia de E14 (nota escrita de la misma tecla a <= 320 ms) | **72** |
| nota de 1-2 pasos que la red no vio | 31 |
| la red la tomó por correcta | 24 |
| otros | 10 |

| Avisos "de más" dados | Con golpe de audio a <= 2 pasos del inicio | Sin golpe |
|---|---|---|
| acertados (135) | **129** | 6 |
| falsos (44) | 4 | **40** |

El filtro de E14 se pensó para ejercicios lentos ("si hay una nota escrita de la misma tecla cerca, el tramo
'de más' es esa nota corrida"). En PianoVAM, con notas densas, casi siempre hay una cerca y borra notas de más
reales. Y casi todos los avisos falsos no tienen golpe de audio: el video ve una tecla apretada que no sonó.

**Tres formas de decidir con el audio** (`golpes_emparejados` marca cada golpe como libre o emparejado con una
nota escrita, con el emparejamiento uno a uno de E23):
- `exigir_golpe`: el tramo "de más" necesita un golpe de audio al inicio; se mantiene el filtro de E14.
- `golpe_libre`: necesita un golpe **libre** (que no explique ninguna nota escrita); reemplaza al filtro de E14.
- `emparejado`: el audio decide solo cuando hay golpe (libre: se avisa; emparejado: es la nota escrita corrida
  y no se avisa); sin golpe, se aplica el filtro de E14.

**Controles en CPU (1 semilla, redes de prueba, sobre lo mejor de E23):**

| | PianoVAM: avisos | PianoVAM: "de más" | Partituras: avisos | Partituras: "de más" |
|---|---|---|---|---|
| E23 (filtro de E14) | 0.775 | 0.599 | 0.645 | 0.746 |
| exigir_golpe | 0.788 | 0.637 | 0.639 | 0.747 |
| golpe_libre | **0.808** | **0.740** | 0.640 | 0.750 |
| **emparejado** | 0.794 | 0.697 | **0.646** | 0.748 |

En partituras, exigir un golpe pierde notas de más reales (el recall baja de 0.61 a 0.57); posible causa, no
verificada: notas de más que el audio simulado no detecta. `emparejado` es la única que no pierde en ninguno
de los dos dominios, y es la que usa el reporte por defecto mientras E24 decide.

**Hipótesis para E24 (3 semillas, redes de Colab):** lo mismo que en los controles. `golpe_libre` gana en
PianoVAM pero pierde en partituras; `emparejado` mejora PianoVAM sin perder en partituras.

**Resultados (2/12, Colab en CPU, redes de E19 y E20, 3 semillas).** Tabla completa:
[`resultados/E24_avisos_de_mas.md`](resultados/E24_avisos_de_mas.md). Se confirma la hipótesis.

| F1 de avisos por nota ("de más") | Partituras (112 tramos) | PianoVAM, 96 grabaciones | PianoVAM, 192 grabaciones |
|---|---|---|---|
| E23 (filtro de E14) | 0.684 (0.805) | 0.839 (0.686) | 0.844 (0.688) |
| exigir_golpe | 0.675 (0.793) | 0.848 (0.713) | 0.854 (0.719) |
| golpe_libre | 0.677 (0.803) | **0.870 (0.813)** | **0.877 (0.823)** |
| **emparejado** | **0.685 (0.812)** | 0.861 (0.785) | 0.866 (0.790) |

1. **`emparejado` mejora en las 9 combinaciones:** +0.002 en partituras (las 3 semillas a favor) y +0.019
   a +0.026 en PianoVAM. En PianoVAM, "de más" pasa de 0.686 a 0.785.
2. **`golpe_libre` es la mejor en PianoVAM** (+0.027 a +0.040; "de más" 0.686 → 0.813), **pero pierde en
   partituras en las 3 semillas** (−0.002 a −0.009): exigir un golpe libre borra notas de más reales que el
   audio no detecta.
3. **`exigir_golpe` es la más precisa** (PianoVAM: 0.93), pero pierde recall en los dos dominios: no conviene.
4. **Por qué la diferencia entre dominios (explicación, no verificada):** en PianoVAM las notas son densas y
   casi toda nota de más tiene una nota escrita de la misma tecla cerca, así que el filtro por distancia de
   E14 hacía mucho daño y el audio lo corrige. En los ejercicios lentos ese filtro casi no estorbaba, y
   exigir el golpe solo quita notas de más reales.

**Decisión.** El reporte usa **`emparejado`** por defecto: es la única que mejora en los dos dominios, y el
destino del proyecto son los ejercicios con metrónomo. Para interpretaciones densas tipo PianoVAM conviene
`golpe_libre` (`reporte_hibrido(..., agregadas="golpe_libre")`).

**Lo ganado sin reentrenar (E21 a E24), mismas redes, avisos por nota:**

| | Híbrido de E11-E14 | E21 promedio | E22 reubicar | E23 emparejar | **E24 "de más"** |
|---|---|---|---|---|---|
| Partituras (112 tramos) | 0.649 | 0.656 | 0.680 | 0.684 | **0.685** (emparejado) |
| PianoVAM, 96 grabaciones | 0.731 | 0.741 | 0.811 | 0.839 | **0.861** (emparejado) / 0.870 (golpe libre) |
| PianoVAM, 192 grabaciones | 0.738 | 0.752 | 0.816 | 0.844 | **0.866** (emparejado) / 0.877 (golpe libre) |

Todo se eligió mirando valid (4 pasos con pocas opciones cada uno): falta confirmarlo en test al cierre del
hito.

### E25 — Test: cierre del hito

Configuración: [`configs/E25_test.yaml`](../configs/E25_test.yaml) (`split: test`). Tabla: `python -m
asistente.resumen E25_test --columnas test`.

**Por qué ahora.** E21 a E24 eligieron, mirando valid, cómo se deciden los ms y los avisos (4 pasos con 2 a
6 opciones cada uno). Al elegir entre varias opciones mirando el mismo conjunto, parte de la mejora puede ser
suerte de ese conjunto: es como estudiar con las preguntas del examen de práctica. Test no se miró nunca, y
es el examen de verdad. Según el protocolo (sección 12.3 de `CLAUDE.md`), se mira solo al cierre de un hito y
**no se vuelve a ajustar nada mirándolo**.

**Qué se mide.** Las mismas redes guardadas de E19 (partituras, 112 tramos) y E20 (PianoVAM + MAESTRO, 96 y
192 grabaciones, ancla en la partitura), 3 semillas, sin reentrenar, con cada etapa del recorrido:

| Etapa | Qué es |
|---|---|
| `regla` | la regla sola, sin red (línea base sin aprendizaje) |
| `hibrido` | estado de la red + ms de la regla (E11-E14) |
| `red` | la red sola (E19-E20) |
| `e21`, `e22`, `e23` | promedio de ms; + notas muy desviadas; + notas repetidas |
| `final` | + avisos "de más" con el golpe emparejado (E24): lo que usa el reporte |
| `golpe_libre` | la variante de E24 para PianoVAM |

**El conjunto test.** Partituras: 21 tramos de obras no vistas (las obras se separan por obra, no por tramo),
estudiante simulado del perfil niño. PianoVAM: las **9** grabaciones de test (6 de nivel avanzado, 2
intermedio y 1 principiante; en valid se usaban 2), 180 s cada una. Mismos errores sorteados que el test del
entrenamiento (misma semilla), comprobado con una prueba automática
(`test_reevaluar_en_test_repite_el_test_del_entrenamiento`).

**Hipótesis (escrita antes de correr).** Se mantiene el orden de valid, regla < híbrido < final, en los dos
dominios. Las cifras pueden bajar un poco respecto de valid, por la parte de la mejora que sea ajuste a
valid. `golpe_libre` sigue siendo mejor que `final` en PianoVAM y peor en partituras.

**Resultados (2/12, Colab en CPU, 3 semillas).** Tabla completa: [`resultados/E25_test.md`](resultados/E25_test.md).

F1 de avisos por nota en **test** (media ± desviación entre semillas):

| Etapa | Partituras (21 tramos) | PianoVAM, red de 96 (9 grabaciones) | PianoVAM, red de 192 (9 grabaciones) |
|---|---|---|---|
| regla sola (sin red) | 0.436 | 0.431 | 0.431 |
| híbrido (E11-E14) | 0.624 ± 0.003 | 0.794 ± 0.003 | 0.811 ± 0.004 |
| red sola (E19-E20) | 0.629 ± 0.002 | 0.805 ± 0.002 | 0.827 ± 0.004 |
| E21 promedio de ms | 0.644 ± 0.001 | 0.808 ± 0.005 | 0.827 ± 0.005 |
| E22 + notas muy desviadas | 0.659 ± 0.000 | 0.868 ± 0.004 | 0.871 ± 0.001 |
| E23 + notas repetidas | 0.659 ± 0.000 | 0.887 ± 0.004 | 0.889 ± 0.001 |
| **final (E24, el reporte)** | **0.662 ± 0.001** | **0.913 ± 0.004** | **0.916 ± 0.000** |
| golpe_libre | 0.661 ± 0.005 | 0.926 ± 0.002 | 0.927 ± 0.002 |

| Final, en test | Partituras | PianoVAM 96 | PianoVAM 192 |
|---|---|---|---|
| precisión / recall | 0.74 / 0.60 | 0.91 / 0.92 | 0.91 / 0.92 |
| no tocada / de más / tarde / antes | 0.684 / 0.789 / 0.585 / 0.612 | 0.965 / 0.855 / 0.911 / 0.931 | 0.969 / 0.857 / 0.913 / 0.935 |
| ms en notas desviadas (regla sola → final) | 71.3 → **53.7** | 50.7 → **40.2** | 50.7 → **39.2** |
| F1 macro de la red (regla sola) | 0.798 (0.596) | 0.854 (0.655) | 0.867 (0.655) |

1. **Se confirma la hipótesis: el orden se mantiene en test.** Regla < híbrido < red sola < final, en los
   tres casos. La configuración final supera al híbrido en **las 9 combinaciones** de dominio y semilla:
   +0.036 a +0.040 en partituras y +0.10 a +0.12 en PianoVAM. También supera a la red sola en las 9.
2. **La red aporta, y mucho:** la regla sola da 0.43-0.44 de avisos; cualquier versión con red pasa de 0.62.
   Es el criterio de la sección 14 de `CLAUDE.md` ("si una red no supera a la regla, no aporta").
3. **Partituras: test queda algo por debajo de valid** (final 0.662 contra 0.685), como se esperaba. La mejora
   frente al híbrido sí se mantiene (+0.038 en test, +0.036 en valid): lo ganado en E21-E24 no era ajuste a
   valid. El paso de E23 (notas repetidas) no cambia nada en test de partituras.
4. **PianoVAM: test queda por encima de valid** (0.913 contra 0.861). Valid tenía solo 2 grabaciones y test 9:
   no es que el modelo sea mejor en test, sino que la cifra de valid era menos estable. La mejora frente al
   híbrido (+0.12) es incluso mayor que en valid (+0.13 contra el híbrido A de E20: 0.731 → 0.861).
5. **golpe_libre:** en PianoVAM vuelve a ganar (+0.009 a +0.014). En partituras, en test, **empata** con
   final (+0.004, −0.007, +0.003), cuando en valid perdía en las 3 semillas. La decisión de E24 (final =
   `emparejado` por defecto) se mantiene: no se cambia nada mirando test.
6. **Lo que más falla en partituras** son los avisos de tiempo (tarde 0.585, antes 0.612): desviaciones chicas,
   de 50 a 100 ms (E17, demo del reporte).

**Cierre del hito.** Con estos números se cierra la etapa de "cómo decidir los avisos" (E11-E25). Test ya se
usó: si en el futuro se cambia algo de esta parte, la nueva comparación debe hacerse en valid, y la cifra de
test de esta sección queda como la del hito.

### Detectores reales: V2N y la CRNN (verificación, 2/12)

Hasta E25 el video y el audio de la entrada eran **simulados** (calibrados con el F1 publicado, D1 y D7). La
rúbrica exige los detectores reales. Lo verificado:

- **V2N** (github.com/yonghyunk1m/V2N, código MIT; pesos `v2n_pianovam.safetensors` de su release v0.1, CC BY
  4.0, 113 MB): los pesos cargan con `strict=True` en el modelo de su `configs/oofv_1s` (28.2 M parámetros, como
  el paper) y la salida `frame_probs` (el *key hold*) es (25, 88) por segundo. `pianovam.DetectorVideo` reproduce
  su entrada: recorte por perspectiva a 800 x 144 con 100 px bajo el teclado, gris, 25 fps, JPEG 95, ventanas de 1
  s cada 13 cuadros, centro de cada ventana. Comprobado contra sus propias funciones: **cuadros idénticos** y
  **ensamblado idéntico** a su `stitch_center`.
- **V2N sobre video real de PianoVAM** (CPU, test): F1 de cuadro del *key hold* contra el MIDI real **0.951** en
  los primeros 40 s de `2024-02-17_21-44-37` (las predicciones publicadas por los autores dan 0.955 en el mismo
  tramo, y nuestra corrida coincide con ellas en **0.988**), y 0.964 en los primeros 8 s de
  `2024-02-14_19-55-17`. El paper reporta 0.909 en todo el test; son tramos cortos.
- **CRNN** (`piano_transcription_inference` 0.0.6): `transcribe(...)["output_dict"]["reg_onset_output"]` existe,
  de forma (cuadros a 100 por s, 88), según su código fuente. Carga sus pesos con `strict=False` (un nombre que no
  coincida fallaría en silencio): por eso se mide su F1 de inicios contra el MIDI real.
- **Los dos, sobre las 9 grabaciones de test (Colab, T4, 180 s cada una)**: tabla en
  [`resultados/detectores_test.md`](resultados/detectores_test.md).

| Detector real | F1 medio contra el MIDI real (mín.-máx.) | Publicado |
|---|---|---|
| V2N, *key hold* del video | **0.918** (0.881-0.953) | 0.909 (test de PianoVAM) |
| CRNN, inicios del audio (±40 ms) | **0.969** (0.953-0.995) | 0.967 (MAESTRO) |

  Los dos rinden lo publicado (la CRNN cargó bien). **Desfase entre audio y video: 0 ms en 8 de 9 grabaciones y
  −40 ms (un paso) en la otra**: en PianoVAM no hace falta corregirlo. Coincide con lo que el simulador asumía
  (calibrado a 0.909 y 0.967, D1 y D7).
- **En train (24 grabaciones) y valid (9), las que usa E27**: tabla en
  [`resultados/detectores_train_valid.md`](resultados/detectores_train_valid.md).

| Detector real | train (24) | valid (9) | test (9) |
|---|---|---|---|
| V2N, *key hold* del video | 0.918 (0.852-0.958) | 0.886 (0.838-0.943) | 0.918 |
| CRNN, inicios del audio (±40 ms) | 0.949 (0.877-0.989) | 0.965 (0.953-0.991) | 0.969 |

  El desfase entre audio y video vuelve a ser 0 ms en 32 de 33 grabaciones (−40 ms en una de valid). V2N rinde
  algo menos en valid (0.886) que en train y test (0.918); en train vio esas grabaciones al entrenarse, así que
  ese 0.918 no es una medida independiente. La CRNN rinde algo menos en train (0.949): dos grabaciones bajan de 0.90
  en audio. Con 9 grabaciones por split, estas diferencias pueden ser de las grabaciones y
  no del detector; no cambian la conclusión: los dos rinden cerca de lo publicado en los tres splits.

### E26 — Detectores reales en test

Configuración: [`configs/E26_detectores_reales.yaml`](../configs/E26_detectores_reales.yaml) (`datos.fuente_eval:
pianovam`: valid y test con las salidas reales de V2N y la CRNN, guardadas en `{raiz}/feats/`). Antes hay que
correr `scripts/verificar_detectores.py --split test --n 9 --max-dur 180`.

**Pregunta.** Con los detectores reales, ¿cuánto rinden las mismas redes de E20 (entrenadas con detectores
simulados), sin reentrenar, en las 9 grabaciones de test? ¿Se mantiene el orden regla < híbrido < final?

**Hipótesis (escrita antes de correr).** El video real se parece al simulado (0.95 medido contra 0.909 del
simulador). El audio real puede diferir más: desfase entre audio y video, pedal, y un detector que el simulador
solo imitó en su F1. Se espera una caída frente a E25 (0.913 con la red de 96 grabaciones), menor si el desfase es
chico; si es grande, lo que más cae son los avisos de tiempo. El orden debería mantenerse. Si la caída es grande,
el siguiente paso es entrenar o afinar la red con salidas reales.

**Resultados (2/12, Colab, Tesla T4, 3 semillas).** Tabla: [`resultados/E26_detectores_reales.md`](resultados/E26_detectores_reales.md).

F1 de avisos por nota en las 9 grabaciones de test, con los detectores simulados (E25) y con los reales (E26):

| | Simulados (E25), red de 96 / 192 | **Reales (E26)**, red de 96 / 192 |
|---|---|---|
| regla sola | 0.431 / 0.431 | 0.489 / 0.489 |
| híbrido (E11-E14) | 0.794 / 0.811 | 0.654 / 0.661 |
| red sola | 0.805 / 0.827 | 0.635 / 0.651 |
| **final** (`emparejado`, el reporte) | 0.913 / 0.916 | **0.824 / 0.822** |
| **`golpe_libre`** (recomendada para PianoVAM en E24) | 0.926 / 0.927 | **0.880 / 0.882** |

| Con detectores reales, red de 96 | final | golpe_libre |
|---|---|---|
| precisión / recall | 0.78 / 0.87 | 0.89 / 0.87 |
| "de más" | 0.667 | 0.821 |
| no tocada / tarde / antes | 0.937 / 0.858 / 0.906 | |
| ms en notas desviadas (regla sola: 54.5) | 46.9 | |
| F1 macro de la red (simulados: 0.854) | 0.668 | |

1. **El orden se mantiene con detectores reales:** regla < híbrido < final, y final supera al híbrido en las 6
   combinaciones (+0.16 a +0.18). Lo construido en E21-E24 sirve igual, y más: con detectores reales la mejora
   frente al híbrido es mayor que con simulados (+0.17 contra +0.12).
2. **La caída frente a lo simulado (0.913 → 0.824) viene casi toda de "de más"** (0.855 → 0.667; precisión 0.91 →
   0.78): con el video real aparecen más tramos "de más" sin golpe de audio que con el simulado. `golpe_libre`,
   que exige ese golpe, la recupera (0.821) y queda en **0.880** (+0.05 a +0.06 sobre final en las 6
   combinaciones). Es el mismo diagnóstico de E24, ahora con detectores reales. La recomendación de E24 para
   PianoVAM (`golpe_libre`) se había tomado en valid, antes de mirar este test.
3. **La red se resiente:** F1 macro 0.854 → 0.668 y red sola 0.805 → 0.635. Se entrenó con detectores
   simulados y ahora ve señales reales (cambio de dominio). Lo que la protege son las reglas de E21-E24, que se
   apoyan en el audio, y el audio real se parece mucho al simulado.
4. **Siguiente paso (E27):** afinar la red con salidas reales de V2N y la CRNN (*fine-tuning*), o entrenarla desde
   cero con ellas, y comparar en valid.

### E27 — Afinar la red con salidas reales

Configuración: [`configs/E27_afinar_reales.yaml`](../configs/E27_afinar_reales.yaml) (entrenamiento) y
[`configs/E27_valid.yaml`](../configs/E27_valid.yaml) (reevaluación en valid real con las estrategias de avisos).
Nuevo: `entrenamiento.inicializar` (carpeta con los pesos de una red ya entrenada; `{semilla}` se reemplaza), que
no cambia la huella de las corridas anteriores.

**Qué se afina y qué no.** Se afina **nuestra red** (la GRU y sus cabezas) para que se acostumbre a las señales
reales. **V2N y la CRNN siguen congelados** (feature extraction, sección 5 de `CLAUDE.md`). Afinar los detectores
(la etapa 2) no se justifica: ya rinden lo publicado sobre PianoVAM (0.918 y 0.969) y V2N se entrenó con el train de
PianoVAM, así que no hay etiquetas nuevas que aprender.

**Variantes** (3 semillas; salidas reales de 24 grabaciones de train y 9 de valid):
- `desde_cero`: la red entrenada solo con salidas reales (lr 1e-3, hasta 80 épocas).
- `afinado`: parte de la red de E20 con 192 grabaciones (misma semilla), lr 1e-4 (10 veces menor), hasta 30 épocas.
- `afinado_mixto`: igual, pero con 24 grabaciones reales y 24 de MAESTRO con detectores simulados.

**Hipótesis (escrita antes de correr).** Afinar recupera buena parte del F1 macro y de la red sola: la red ya sabe
la tarea y solo tiene que acostumbrarse a las señales reales (sobre todo a los tramos "de más" del video sin golpe
de audio). Desde cero con 24 grabaciones queda por debajo (E18: con 24 grabaciones simuladas, 0.733 de F1 macro).
Sumar MAESTRO simulado ayuda poco o nada al afinar. Se elige en valid real (9 grabaciones); test, una sola vez al
final.

**Resultados (Colab, GPU, 3 semillas; valid real: 9 grabaciones con V2N y la CRNN).** Tablas:
[`resultados/E27_afinar_reales.md`](resultados/E27_afinar_reales.md) (entrenamiento) y
[`resultados/E27_valid.md`](resultados/E27_valid.md) (reevaluación con las estrategias de avisos).

| Red | F1 macro | Avisos red sola | Avisos final | Avisos `golpe_libre` | ms final | "de más" (final) |
|---|---|---|---|---|---|---|
| E20 sin afinar (192 grabaciones simuladas) | 0.605 | 0.605 | 0.781 | 0.839 | 61.4 | 0.616 |
| `desde_cero` (24 reales) | 0.756 | 0.678 | 0.834 | 0.844 | 66.1 | 0.763 |
| **`afinado`** (E20 + 24 reales, lr 1e-4) | **0.798** | **0.730** | **0.847** | **0.860** | **57.7** | 0.773 |
| `afinado_mixto` (+ 24 de MAESTRO simulado) | 0.791 | 0.717 | 0.840 | 0.855 | 58.2 | 0.755 |

Regla sola en valid real: 0.424 de avisos y 78.3 ms.

1. **Se confirma la hipótesis: afinar es lo mejor**, y gana en las 3 semillas a las otras tres redes en avisos
   final y `golpe_libre`. Frente a la red de E20 sin afinar, el F1 macro sube de 0.605 a 0.798 y la red sola de
   0.605 a 0.730: la red se acostumbra a las señales reales.
2. **Lo que más mejora es "de más"** (0.616 → 0.773 con final): justo el punto débil que E26 encontró con el video
   real (tramos de tecla hundida sin golpe de audio). La precisión de los avisos final sube de 0.74 a 0.84.
3. **Como se esperaba, la mejora en los avisos es menor que en la red** (final +0.066, `golpe_libre` +0.021),
   porque las reglas de E21-E24 ya compensaban parte del cambio de dominio. `golpe_libre` sigue siendo la mejor
   estrategia en PianoVAM (0.860).
4. **Desde cero con 24 grabaciones reales queda por debajo de afinar** (0.756 contra 0.798 de F1 macro, y mide peor
   los ms: 66 contra 58): lo aprendido con 192 grabaciones simuladas sirve como punto de partida (transfer
   learning entre dominios, de simulado a real).
5. **Sumar MAESTRO simulado al afinar no ayuda** (0.791 contra 0.798; peor en las 3 semillas): una vez que hay
   datos reales, mezclar simulados los diluye.
6. **Elegida:** `afinado` con `golpe_libre`. Test, una sola vez: [`configs/E27_test.yaml`](../configs/E27_test.yaml)
   (la afinada contra la red de E20 sin afinar en las 9 grabaciones de test; celda **E27 (4/4)** del cuaderno, en
   CPU).

**Test (una sola vez, 9 grabaciones con detectores reales, 3 semillas; commit `e9f81f7`).** Configuración:
[`configs/E27_test.yaml`](../configs/E27_test.yaml); tabla: [`resultados/E27_test.md`](resultados/E27_test.md).
La red de E20 sin afinar reproduce exactamente E26.

| En test (detectores reales) | E20 sin afinar (E26) | **Afinada (E27)** |
|---|---|---|
| F1 macro de la red | 0.685 | **0.854** |
| Avisos: regla sola | 0.489 | 0.489 |
| Avisos: híbrido (E11-E14) | 0.661 | 0.774 |
| Avisos: red sola | 0.651 | 0.785 |
| Avisos: final (`emparejado`) | 0.822 | 0.887 |
| **Avisos: `golpe_libre`** (la elegida para PianoVAM) | 0.882 | **0.902** |
| Final: precisión / recall | 0.77 / 0.88 | 0.87 / 0.90 |
| Final: "de más" | 0.658 | 0.812 |
| ms en notas desviadas (regla sola: 54.5) | 46.3 | **42.7** |

1. **Se confirma en test lo elegido en valid**, en las 3 semillas: la afinada supera a la de E20 en todas las
   medidas. Con `golpe_libre`, los avisos llegan a **0.902** (precisión 0.90, recall 0.90), contra 0.489 de la
   regla sola.
2. **Afinar recupera buena parte de lo que se perdió al pasar a detectores reales:** con `final`, la caída de 0.916
   (simulados, E25, red de 192) a 0.822 (reales) se recupera hasta 0.887, unos dos tercios; con `golpe_libre`, de
   0.927 a 0.882 y vuelve a 0.902. Lo que más se recupera es "de más" (0.658 → 0.812).
3. **Como en valid, la mejora es mayor en la red que en los avisos** (red sola +0.134, `golpe_libre` +0.020): las
   reglas de E21-E24 ya cubrían parte del cambio de dominio, y ahora la red también.
4. **Resultado para entregar** (PianoVAM, detectores reales, test): red afinada con `golpe_libre`, **0.902** de F1
   de avisos por nota y **43 ms** de error en las notas desviadas. Test ya se usó: cualquier cambio posterior se
   compara en valid.

### Demo en vivo: red para las entradas del MIDI del teclado (7/12)

Configuración: [`configs/demo_midi.yaml`](../configs/demo_midi.yaml) (entrenamiento) y
[`configs/demo_midi_valid.yaml`](../configs/demo_midi_valid.yaml) (avisos). Tabla:
[`resultados/demo_midi.md`](resultados/demo_midi.md). Guía: [`DEMO.md`](DEMO.md).

**Para qué.** En la demo en vivo (`scripts/demo_vivo.py`), el video y el audio se reemplazan por el MIDI del teclado
(USB): V2N y la CRNN también miran hacia adelante y no sirven para avisar mientras se toca. Esas entradas son casi
perfectas, como el simulador del cuaderno original (`datos.detector: simple`), y ninguna red entrenada hasta ahora
las vio. Se entrenó una igual a la de E19 (partituras, 112 tramos, perfil mixto) con ese simulador y sin desfase
audio-video. **Es un modelo para la demo, no un resultado del proyecto.**

**Resultados (CPU, 3 semillas, valid: 16 tramos de obras no vistas, perfil niño).**

| | F1 macro | Avisos | Precisión / recall | No tocada / de más / tarde / antes | ms en desviadas |
|---|---|---|---|---|---|
| regla sola | 0.778 | 0.626 | 0.68 / 0.58 | 0.557 / 0.818 / 0.550 / 0.576 | 41.8 |
| **regla + posprocesado de E22-E24** | 0.778 | **0.802** | 0.94 / 0.70 | 0.788 / 0.972 / 0.724 / 0.750 | 42.0 |
| red + ms de la regla (híbrido) | 0.929 ± 0.002 | 0.754 ± 0.003 | 0.90 / 0.65 | 0.701 / 0.937 / 0.688 / 0.712 | 41.8 |
| red sola | 0.929 ± 0.002 | 0.699 ± 0.009 | 0.80 / 0.62 | 0.701 / 0.937 / 0.601 / 0.615 | 45.0 |
| red + posprocesado (final, el del reporte) | 0.929 ± 0.002 | 0.770 ± 0.003 | 0.90 / 0.67 | 0.761 / 0.948 / 0.689 / 0.722 | **38.9** |

1. **La hipótesis se cumple a medias.** La red gana con claridad celda por celda (F1 macro 0.929 contra 0.778;
   omitidas 0.84 contra 0.59), pero **en los avisos gana la regla con el mismo posprocesado** (0.802 contra 0.770),
   en las 3 semillas y en los cuatro tipos de aviso. La red solo mide un poco mejor los ms (39 contra 42).
2. **Por qué:** con entradas perfectas, el problema se reduce a emparejar lo tocado con lo escrito, y eso es justo lo
   que hace el posprocesado de E22-E24 con el golpe de audio. La red aporta cuando las entradas tienen errores: con
   detectores calibrados (E25, partituras: regla 0.436, final 0.662) y con V2N y la CRNN reales (E27: regla 0.489,
   red afinada 0.902).
3. **En vivo** (Minueto simulado, perfil niño, 10 tomas; errores reales sacados del MIDI con
   `demo.eventos_reales`): regla 0.910 y red 0.903 de F1 de avisos; los avisos que llegan en vivo son exactamente
   los del reporte completo; retraso mediano 1.9 s (90 % por debajo de 2.3 s). El Minueto está en el train de
   partituras: la red vio esa partitura (con estudiantes simulados).
4. **Decisión:** la demo en vivo usa por defecto la regla con el posprocesado (`--modelo regla`); la red se puede
   mostrar con `--modelo`. Para la defensa, el mensaje es el punto 2: con MIDI perfecto basta una regla; la red hace
   falta con video y audio reales.

## Síntesis (para el informe y la defensa)

- **Qué se construyó además del notebook:**
  - Detectores simulados calibrados con el F1 publicado (en ejercicios y en notas reales de PianoVAM).
  - Modo metrónomo, en el que la partitura es la referencia.
  - Perfil niño.
  - Línea base sin aprendizaje.
  - Métricas pensadas en lo que ve el estudiante (avisos, ms en notas desviadas).
  - Once barridos registrados con commit, configuración y semillas.
- **Datasets usados (el profesor pidió más de uno):** partituras reales de iniciación de Mutopia (D8, E15),
  interpretaciones reales de PianoVAM (MIDI; D6, D7, E09, E13) y de MAESTRO (MIDI; D9, E16). Video y audio
  reales de PianoVAM, procesados por V2N y la CRNN, desde E26.
- **Qué se aprendió:**
  -1. (E15-E18) Datos reales en lugar de inventados: entrenar con partituras reales de iniciación sube el F1
     en obras reales de 0.641 a 0.765, y con los 112 tramos llega a 0.819 (E17). MAESTRO rinde para entrenar
     igual que PianoVAM, y PianoVAM + MAESTRO con 96 grabaciones llega a 0.780 en PianoVAM (E18, Colab con
     GPU y 3 semillas; con 6 de PianoVAM eran 0.638). Con suficientes datos, la red alcanza a la regla en los
     ms en partituras (49 contra 62 ms). En PianoVAM, la red con ancla tocada parecía empatar (67 contra 66),
     pero leída en el inicio real; ubicando ella misma el inicio, mide mucho peor (E20).
  -2. (E19-E20) Medir igual cambia las conclusiones. En partituras el híbrido A sigue ganando por poco (0.649
     contra 0.638 de avisos): la red mide mejor las notas desviadas pero inventa más desviaciones. En
     PianoVAM, con 96 grabaciones o más, el ancla en la partitura supera a la tocada (al revés que en E13,
     con 6), y con 192 la **red sola** es la mejor: 0.754 de avisos contra 0.738 del híbrido A y 0.700 del B.
     El F1 macro habría elegido el modelo equivocado: para entregar, mirar los avisos.
  -3. (E21) Dos medidas mejor que una: promediar los ms de la red y de la regla (sin reentrenar) supera al
     híbrido en los dos dominios y da los menores ms (partituras: 0.656 de avisos y 49 ms; PianoVAM con 96
     grabaciones: 0.741 y 63 ms). Exigir que las dos coincidan antes de avisar corta avisos falsos, pero
     pierde demasiados verdaderos.
  -4. (E22) Mirar los errores uno por uno paga: una nota tocada muy lejos de su lugar no es "no tocada". Si
     el audio encuentra esa tecla cerca, avisarla como "tarde"/"temprano" sube los avisos a 0.680 en
     partituras y a 0.811 en PianoVAM (96 grabaciones), sin reentrenar y en todas las semillas.
  -5. (E23) Un golpe de audio explica una sola nota: emparejar uno a uno las notas repetidas de la misma
     tecla quita los ms prestados. Con E21 a E23, sin reentrenar, los avisos pasan de 0.649 a 0.684 en
     partituras y de 0.731 a 0.839 en PianoVAM (96 grabaciones), sobre todo por más precisión.
  -6. (E24) Que el audio decida los avisos "de más": un filtro pensado para ejercicios lentos borraba notas de
     más reales en PianoVAM. Con el golpe de audio emparejado, "de más" sube de 0.686 a 0.785 en PianoVAM sin
     perder en partituras. Sin reentrenar, E21 a E24: 0.649 → 0.685 en partituras y 0.731 → 0.861 en
     PianoVAM.
  -7. (E25, test) Todo se confirma en el conjunto que no se miró nunca: avisos por nota de 0.436 (regla sola)
     y 0.624 (híbrido) a **0.662** en partituras, y de 0.431 y 0.794 a **0.913** en PianoVAM, con menos ms de
     error (71 → 54 y 51 → 40). La configuración final gana al híbrido y a la red sola en todas las semillas.
  -8. (E26-E27, detectores reales) Con V2N y la CRNN reales, las mismas redes bajan (final 0.913 → 0.824 en test),
     sobre todo por avisos "de más" del video real. Afinar la red con 24 grabaciones reales la recupera: en valid
     real, F1 macro 0.605 → 0.798 y avisos 0.839 → 0.860 con `golpe_libre`. Afinar gana a entrenar desde cero con
     esas 24 grabaciones (0.756) y a sumar MAESTRO simulado (0.791). Los detectores quedan congelados. **En test**
     (una sola vez): F1 macro 0.685 → 0.854 y avisos **0.882 → 0.902** con `golpe_libre` (final 0.822 → 0.887),
     con 43 ms de error en las notas desviadas. Es el resultado final con detectores reales.
  -9. (Demo en vivo, 7/12) Con las entradas perfectas del MIDI del teclado, una regla con el posprocesado de E22-E24
     da mejores avisos que una red entrenada para esas entradas (0.802 contra 0.770 en valid). La red hace falta
     cuando las entradas tienen errores, como las de V2N y la CRNN (E27: 0.489 de la regla contra 0.902).
  0. (E11-E14) Aprender el juicio y medir lo medible: la red decide el estado de cada nota y una medición
     explícita en el inicio escrito da los ms. Es la mayor mejora de la bitácora, y se mantiene en el perfil
     niño (E12) y con notas reales de PianoVAM (E13), donde da el mejor F1 de avisos y los menores ms. El
     ancla con la que se entrena la red depende del dominio y de cuántos datos hay: en la partitura para
     ejercicios con metrónomo (híbrido A); en notas reales cortas y densas, en el inicio tocado con pocos
     datos (híbrido B, E13) y en la partitura con 96 grabaciones o más (E20).
  1. La partitura es imprescindible (E01): respalda el requisito del profesor.
  2. La GRU bidireccional es la mejor opción del curso (E02), pero necesita capacidad (E03), entrenamiento
     (E00, E03) y pesos de clase (E04). Con la configuración del notebook ni siquiera superaba a una regla.
  3. Los datos pesan más que la arquitectura: la curva de aprendizaje no se aplana (E07), y el cambio de
     dominio adulto → niño solo se corrige con datos parecidos al destino (E05). **PianoVAM sirve para
     empezar, pero el proyecto necesita grabaciones de estudiantes.**
  4. La sincronización audio/video importa (E06), y el aumento de desfase es gratis y hace que la red use el
     audio (E10).
  5. Los posprocesados dependen del dominio (E00 contra E09).
  6. El pulso explícito no hace falta: la partitura ya trae el ritmo (E08).
- **Punto débil abierto (hasta E10):** la desviación en ms; en adulto la regla medía mejor (72 contra 83 ms).
  **E11 lo resuelve** anclando la desviación en la partitura y midiendo los ms con la regla dentro de un
  híbrido: F1 macro 0.834, F1 de avisos 0.722 y 32 ms.

## Propuestas de mejora (siguientes experimentos)

1. ~~Reformular la salida de desviación~~ **hecho en E11**, y probado en niño (E12) y en PianoVAM (E13).
   El híbrido con la red de ancla tocada (B) también está hecho: es el mejor en PianoVAM, y el A en los
   ejercicios. El híbrido ya llega al reporte del estudiante (`reporte.py`). Siguiente paso: avisos por
   nota escrita, para que una nota no se avise varias veces (ver la sección del reporte).
2. **Rama de audio propia:** ensanchar el pulso de inicio (±1 paso) o proyectar el audio por separado antes
   de juntarlo, para que la red lo use aunque el video esté sincronizado (E01 contra E10).
3. **PianoVAM con todas las grabaciones de train** (y ext-train, que trae 8 de principiantes) usando
   `fuente: pianovam_midi` y `configs/recomendado.yaml`, con `min_pasos_aviso: 1`.
4. ~~Fine-tuning (etapa 2)~~ **hecho en E27**: se afina nuestra red con salidas reales (gana a entrenarla desde
   cero); V2N y la CRNN quedan congelados porque ya rinden lo publicado.
5. ~~Red sola contra híbrido~~ **hecho en E19 y E20**; ~~bajar los avisos falsos de la red~~ **hecho en E21**
   (gana el promedio), y ya está en el reporte del estudiante; la demo ya usa la red de 112 tramos.
   Siguiente: confirmarlo en test. Ideas que salen de la demo: ~~avisar "muy desviada" en vez de "no se
   tocó"~~ (**hecho en E22**, gana la variante amplia) y ~~emparejar mejor las notas repetidas~~ (**hecho
   en E23**). ~~El aviso "de más" en PianoVAM~~ (**hecho en E24**: 0.686 → 0.785).


## Estado de los experimentos

| ID | Pregunta | Estado |
|---|---|---|
| E00 | Líneas base: regla vs GRU del notebook vs 40 épocas vs MLP | **hecho** (arriba) |
| E01 | ¿Qué aporta cada entrada? ¿Hace falta la partitura en la entrada? | **hecho** |
| E02 | MLP vs GRU causal vs GRU bi vs LSTM vs 2 capas | **hecho** |
| E03 | Rejilla lr × tamaño oculto | **hecho** |
| E04 | Pesos de clase, pérdida focal, peso de la desviación | **hecho** |
| E05 | Cambio de dominio adulto → niño y cómo compensarlo | **hecho** |
| E06 | Robustez al desfase audio/video | **hecho** |
| E07 | Curva de aprendizaje (cuántas grabaciones) y detector simple vs calibrado | **hecho** |
| E08 | ¿Ayuda darle a la red el pulso del metrónomo como entrada? | **hecho** |
| E09 | Notas reales de PianoVAM (MIDI) con detectores simulados: ¿la GRU supera a la regla? | **hecho** |
| E10 | Modelo recomendado (256 unidades, 80 épocas, aumento de desfase) contra la regla | **hecho** |
| E11 | Salida de desviación: regresión o intervalos × ancla tocada o en la partitura, más el híbrido | **hecho** |
| E12 | El híbrido en el perfil niño | **hecho** |
| E13 | El híbrido con notas reales de PianoVAM | **hecho** |
| E14 | Avisos por nota escrita (un aviso como mucho por nota) | **hecho** |
| E15 | Partituras reales de iniciación (Mutopia): entrenar con generadas, reales o mezcla | **hecho** |
| E16 | MAESTRO como segundo dataset: ¿más datos o datos distintos? (evaluado en PianoVAM) | **hecho** |
| E17 | Escalar partituras reales: 24 → 56 → 112 tramos | **hecho** (3 semillas en Colab con GPU) |
| E18 | Escalar PianoVAM + MAESTRO: 12 → 24 → 48 → 96 grabaciones | **hecho** (96 y 3 semillas en Colab con GPU) |
| E19 | Red sola contra híbrido A en partituras (112 tramos), medidos igual | **hecho** (gana el híbrido A, por poco) |
| E20 | Red sola (ancla en la partitura) contra híbrido B en PianoVAM + MAESTRO (96 y 192), medidos igual | **hecho** (con 192 gana la red sola) |
| E21 | Con las redes de E19 y E20, 6 formas de decidir los avisos (reevaluación, sin reentrenar) | **hecho** (gana el promedio de red y regla) |
| E22 | Nota muy desviada en vez de "no se tocó" (reevaluación, sin reentrenar) | **hecho** (gana la amplia; ya en el reporte) |
| E23 | Notas repetidas: cada golpe de audio explica una sola nota escrita (reevaluación) | **hecho** (mejora en todo; ya en el reporte) |
| E24 | Avisos "de más" con respaldo del audio (reevaluación) | **hecho** (emparejado en el reporte; golpe libre para PianoVAM) |
| E25 | **Test** (cierre del hito): cada etapa, de la regla sola al reporte final | **hecho** (se mantiene el orden; final 0.662 / 0.913) |
| E26 | **Detectores reales** (V2N y la CRNN) en test, redes de E20 sin reentrenar | **hecho** (final 0.824; golpe_libre 0.880) |
| E27 | **Afinar** la red con salidas reales contra entrenarla desde cero (valid real; test al cierre) | **hecho** (gana afinar; test: avisos 0.902 con `golpe_libre`) |

## Limitaciones (para el informe)

- Datos sintéticos y errores simulados: más limpios que los de un niño real.
- En modo `desde_tocado` (E00, E09 y todo PianoVAM) la partitura se fabrica a partir de lo tocado, así que
  el jitter natural del intérprete queda absorbido en la partitura. El modo metrónomo (D5) lo corrige para
  los ejercicios sintéticos.
- Tempo fijo; si el estudiante se salta compases, el reporte de compás se desfasa.
- El error en ms de una red con ancla tocada (E10, E13, E16, E18) se mide en el inicio tocado real, que en
  uso no se conoce: es optimista. La regla, el híbrido y las redes con ancla en la partitura no tienen esa
  ventaja (ver E20).
- Nada de esto se ha evaluado todavía con V2N y la CRNN reales: las salidas de los detectores son simuladas
  (calibradas con el F1 publicado, D1 y D7).
- valid tiene solo 4 grabaciones sintéticas (o 2 de PianoVAM): diferencias menores que ~2 desviaciones
  estándar entre semillas no se deben tomar como mejoras.
