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

## Resultados

Todos los resultados de esta sección son con **datos sintéticos** (detector calibrado), en el conjunto
valid (4 grabaciones de 60 s) y en CPU. E00 usa el modo `desde_tocado`; desde E01, el modo metrónomo (D5).

### E00 — Líneas base

Configuración: `configs/E00_lineas_base.yaml`. Tabla completa: [`resultados/E00_lineas_base.md`](resultados/E00_lineas_base.md).

Commit `dd62d3a`, 3 semillas, media ± desviación estándar. "post3" = posprocesado que solo avisa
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

## Experimentos planificados

| ID | Pregunta | Estado |
|---|---|---|
| E00 | Líneas base: regla vs GRU del notebook vs 40 épocas vs MLP | **hecho** (arriba) |
| E01 | ¿Qué aporta cada entrada? ¿Hace falta la partitura en la entrada? | listo para correr |
| E02 | MLP vs GRU causal vs GRU bi vs LSTM vs 2 capas | listo para correr |
| E03 | Rejilla lr × tamaño oculto | listo para correr |
| E04 | Pesos de clase, pérdida focal, peso de la desviación | listo para correr |
| E05 | Cambio de dominio adulto → niño y cómo compensarlo | listo para correr |
| E06 | Robustez al desfase audio/video | listo para correr |
| E07 | Curva de aprendizaje (cuántas grabaciones) y detector simple vs calibrado | listo para correr |
| E08 | ¿Ayuda darle a la red el pulso del metrónomo como entrada? | listo para correr |
| E09 | Notas reales de PianoVAM (MIDI) con detectores simulados: ¿la GRU supera a la regla? | listo para correr |

## Limitaciones (para el informe)

- Datos sintéticos y errores simulados: más limpios que los de un niño real.
- La partitura se fabrica a partir de lo tocado, así que el jitter natural del intérprete queda absorbido
  en la partitura y no se mide como desviación.
- Tempo fijo; si el estudiante se salta compases, el reporte de compás se desfasa.
- Nada de esto se ha evaluado todavía con V2N y la CRNN reales.
