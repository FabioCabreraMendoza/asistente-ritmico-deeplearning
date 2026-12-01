# Ejemplo de reporte para el estudiante

Generado por `python scripts/demo_reporte.py` (commit `f769814`). Ejercicio sintético de valid
del **perfil niño** (simulado), 77 BPM en 4/4, 60 s. Modelo: híbrido A
(`configs/recomendado.yaml`, 12 grabaciones de entrenamiento y 40 épocas; la red decide qué pasó con
cada nota y la regla mide los ms en el inicio escrito).

**Este ejercicio:** 72 avisos del asistente y 37 errores reales. Coinciden 28
(precisión 0.39, recall 0.76, F1 0.51; mismo tipo, misma tecla y ±80 ms).
Es un solo ejercicio: la cifra confiable es el F1 de avisos promediado de E12 (0.554 ± 0.017).

## Lo que el asistente le dice al estudiante

```
Ejercicio a 77 BPM en 4/4. Notas escritas: 80.
  Bien: 36 · No tocadas: 27 · De más: 28 · Fuera de tiempo: 17 (8 tarde, 9 antes)
Compás 1:
  - tiempo 2 · Si4: se tocó pero no está en la partitura
  - tiempo 2 · Re#2: se tocó pero no está en la partitura
  - tiempo 2 · Mi4: 80 ms antes de tiempo
  - tiempo 2.75 · Fa#4: no se tocó
  - tiempo 3 · Do#4: no se tocó
  - tiempo 4.5 · Do#4: 160 ms tarde
Compás 2:
  - tiempo 1 · Sol2: 200 ms antes de tiempo
  - tiempo 1.25 · Re4: no se tocó
Compás 3:
  - tiempo 3 · La#4: se tocó pero no está en la partitura
  - tiempo 3.5 · Mi4: no se tocó
  - tiempo 4 · Mi4: no se tocó
  - tiempo 4.5 · Fa#4: no se tocó
Compás 4:
  - tiempo 2.75 · Fa#4: no se tocó
  - tiempo 3.25 · Re5: se tocó pero no está en la partitura
  - tiempo 3.5 · Re5: 280 ms antes de tiempo
Compás 5:
  - tiempo 2.75 · Re5: se tocó pero no está en la partitura
  - tiempo 4 · Mi5: 160 ms tarde
Compás 6:
  - tiempo 1 · Re5: 120 ms tarde
  - tiempo 1.5 · Re5: se tocó pero no está en la partitura
  - tiempo 2 · La4: no se tocó
Compás 7:
  - tiempo 1 · Sol4: se tocó pero no está en la partitura
  - tiempo 4.75 · La#4: se tocó pero no está en la partitura
Compás 8:
  - tiempo 1 · La#4: 320 ms antes de tiempo
  - tiempo 1.5 · La#4: no se tocó
  - tiempo 2 · Si4: no se tocó
  - tiempo 2.75 · Si4: no se tocó
  - tiempo 3 · Si4: no se tocó
Compás 9:
  - tiempo 1 · Re#2: se tocó pero no está en la partitura
  - tiempo 2.75 · Fa2: se tocó pero no está en la partitura
  - tiempo 4.75 · Sol3: no se tocó
Compás 10:
  - tiempo 1 · Do#2: se tocó pero no está en la partitura
  - tiempo 1.75 · Re#2: se tocó pero no está en la partitura
  - tiempo 2 · Re4: 240 ms tarde
  - tiempo 2.5 · Re#2: se tocó pero no está en la partitura
  - tiempo 3.5 · Re#2: se tocó pero no está en la partitura
  - tiempo 4 · Re4: se tocó pero no está en la partitura
  - tiempo 4 · La3: 160 ms tarde
  - tiempo 4.25 · Re#2: se tocó pero no está en la partitura
Compás 11:
  - tiempo 1 · La3: se tocó pero no está en la partitura
  - tiempo 2.75 · Mi3: no se tocó
  - tiempo 4.5 · Fa3: no se tocó
Compás 12:
  - tiempo 3 · Si3: no se tocó
  - tiempo 4 · Fa#3: se tocó pero no está en la partitura
Compás 13:
  - tiempo 3.75 · Re4: no se tocó
Compás 14:
  - tiempo 1 · Sol3: no se tocó
  - tiempo 2.5 · Do3: no se tocó
  - tiempo 4 · La3: no se tocó
Compás 15:
  - tiempo 1 · Re#3: no se tocó
  - tiempo 1.25 · Fa3: se tocó pero no está en la partitura
  - tiempo 1.5 · Fa3: 280 ms antes de tiempo
  - tiempo 3.25 · Fa3: no se tocó
  - tiempo 4.5 · Fa3: no se tocó
Compás 16:
  - tiempo 1 · La#3: 80 ms antes de tiempo
  - tiempo 4 · Si3: 160 ms tarde
  - tiempo 4 · Si3: no se tocó
  - tiempo 4.5 · Si3: 120 ms tarde
  - tiempo 4.75 · La#3: se tocó pero no está en la partitura
Compás 17:
  - tiempo 1 · Mi2: 120 ms tarde
  - tiempo 2 · Mi3: se tocó pero no está en la partitura
  - tiempo 2 · La3: se tocó pero no está en la partitura
  - tiempo 2 · La#3: se tocó pero no está en la partitura
  - tiempo 2.5 · La#3: se tocó pero no está en la partitura
Compás 18:
  - tiempo 1 · La4: se tocó pero no está en la partitura
  - tiempo 1.5 · La3: 80 ms antes de tiempo
  - tiempo 3.25 · La3: no se tocó
  - tiempo 3.5 · Mi3: 80 ms antes de tiempo
  - tiempo 4.5 · Do3: no se tocó
Compás 19:
  - tiempo 1 · Fa2: se tocó pero no está en la partitura
  - tiempo 1.75 · Sol2: se tocó pero no está en la partitura
  - tiempo 1.75 · Do3: no se tocó
  - tiempo 2 · Fa3: 80 ms antes de tiempo
  - tiempo 2.5 · Mi3: se tocó pero no está en la partitura
```

## Lo que realmente pasó (etiquetas de la simulación)

```
Ejercicio a 77 BPM en 4/4. Notas escritas: 80.
  Bien: 50 · No tocadas: 11 · De más: 7 · Fuera de tiempo: 19 (12 tarde, 7 antes)
Compás 1:
  - tiempo 3 · Do#4: no se tocó
  - tiempo 4.5 · Do#4: 175 ms tarde
Compás 2:
  - tiempo 1 · Sol2: 184 ms antes de tiempo
  - tiempo 1 · Re4: no se tocó
Compás 3:
  - tiempo 3 · La#4: se tocó pero no está en la partitura
  - tiempo 3.5 · Mi4: no se tocó
  - tiempo 4.5 · Fa#4: no se tocó
Compás 4:
  - tiempo 3.5 · Re5: 235 ms antes de tiempo
Compás 5:
  - tiempo 4 · Mi5: 187 ms tarde
Compás 6:
  - tiempo 1 · Re5: 115 ms tarde
  - tiempo 1.5 · La4: 128 ms tarde
  - tiempo 2 · La4: 224 ms tarde
Compás 7:
  - tiempo 1 · Sol4: se tocó pero no está en la partitura
Compás 8:
  - tiempo 1 · La#4: 281 ms antes de tiempo
  - tiempo 2 · Si4: 69 ms antes de tiempo
Compás 10:
  - tiempo 1 · Do#2: se tocó pero no está en la partitura
  - tiempo 2 · Re4: 258 ms tarde
  - tiempo 4 · La3: 157 ms tarde
Compás 12:
  - tiempo 2 · Si3: no se tocó
  - tiempo 3 · Si3: no se tocó
  - tiempo 4 · Fa#3: se tocó pero no está en la partitura
Compás 13:
  - tiempo 1 · Re#4: 78 ms tarde
Compás 14:
  - tiempo 1 · Sol3: no se tocó
  - tiempo 2.5 · Do3: 59 ms antes de tiempo
  - tiempo 4 · La3: no se tocó
Compás 15:
  - tiempo 1 · Re#3: 188 ms tarde
  - tiempo 1.5 · Fa3: 236 ms antes de tiempo
  - tiempo 3.5 · Si3: no se tocó
  - tiempo 4.5 · Fa3: no se tocó
Compás 16:
  - tiempo 4 · Si3: 148 ms tarde
  - tiempo 4.5 · Si3: 159 ms tarde
Compás 17:
  - tiempo 1 · Mi2: 169 ms tarde
  - tiempo 2 · La3: se tocó pero no está en la partitura
Compás 18:
  - tiempo 1 · La4: se tocó pero no está en la partitura
  - tiempo 3.5 · Mi3: 52 ms antes de tiempo
  - tiempo 4.5 · Do3: no se tocó
Compás 19:
  - tiempo 1 · Fa2: se tocó pero no está en la partitura
```
