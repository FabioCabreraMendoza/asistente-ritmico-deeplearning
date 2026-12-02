# Ejemplo de reporte para el estudiante

Generado por `python scripts/demo_reporte.py` (commit `cfb22bf`). Tramo de valid de una
**partitura real de iniciación** (SchumannR/O68/schumann-op68-10-gai-laboureur, Creative Commons Attribution-ShareAlike 2.5; obra no vista en
entrenamiento), tocada por un **estudiante simulado** (perfil niño) a 54 pulsos por minuto en
4/4. Modelo: red ya entrenada de `E19_red_sola_partituras/partituras_112/s1` (commit del modelo `e27c234`; 112 tramos de entrenamiento, 80 épocas como máximo, semilla 1), con avisos por nota escrita: la red
decide qué pasó con cada nota, y los ms son el **promedio** de lo que mide la red y lo que mide la regla en
el inicio escrito (E21). Una nota tocada muy lejos de su lugar se avisa como desviada, no como "no se tocó",
si el audio encuentra la tecla cerca (E22).

**Este ejercicio:** 74 avisos del asistente y 99 errores reales. Coinciden 58
(precisión 0.78, recall 0.59, F1 0.67; mismo tipo, misma tecla y ±80 ms).
Con los ms de la regla sola habrían sido 65 avisos, con F1 0.67
(precisión 0.85, recall 0.56). Es un solo tramo: las cifras confiables
son las de E21 y E22, promediadas en 16 tramos y 3 semillas (partituras, 112 tramos: 0.680 de F1 de avisos
con todo, contra 0.649 del híbrido de E11-E14).

## Lo que el asistente le dice al estudiante

```
Ejercicio a 54 BPM en 4/4. Notas escritas: 156.
  Bien: 99 · No tocadas: 16 · De más: 17 · Fuera de tiempo: 41 (15 tarde, 26 antes)
Compás 1:
  - tiempo 3 · La3: no se tocó
  - tiempo 3.5 · Do4: 235 ms antes de tiempo (muy desviada)
Compás 2:
  - tiempo 4 · La4: no se tocó
  - tiempo 4 · Do5: no se tocó
  - tiempo 4.5 · Sol4: se tocó pero no está en la partitura
Compás 3:
  - tiempo 1.5 · La#3: 244 ms tarde (muy desviada)
  - tiempo 4 · Do4: 115 ms tarde
  - tiempo 4.5 · Do3: 105 ms tarde
Compás 4:
  - tiempo 2 · La4: se tocó pero no está en la partitura
  - tiempo 2 · La#3: se tocó pero no está en la partitura
  - tiempo 2 · Do4: 189 ms antes de tiempo
  - tiempo 3 · Sol4: no se tocó
  - tiempo 3.5 · Do3: 103 ms antes de tiempo
  - tiempo 4 · Mi4: 120 ms tarde
  - tiempo 4 · Do5: no se tocó
  - tiempo 4.5 · La#4: se tocó pero no está en la partitura
Compás 5:
  - tiempo 1.5 · Fa3: no se tocó
  - tiempo 2 · Do5: se tocó pero no está en la partitura
  - tiempo 2 · Sol3: se tocó pero no está en la partitura
  - tiempo 3.5 · Do4: 51 ms antes de tiempo
  - tiempo 4 · Fa4: 67 ms tarde
Compás 6:
  - tiempo 1.5 · La#3: 224 ms antes de tiempo (muy desviada)
  - tiempo 2 · Re4: 161 ms antes de tiempo
  - tiempo 2 · Re5: 72 ms antes de tiempo
  - tiempo 3 · Re4: 123 ms tarde
  - tiempo 4 · La4: 320 ms antes de tiempo (muy desviada)
  - tiempo 4 · Do5: 113 ms antes de tiempo
Compás 7:
  - tiempo 2 · Do5: 233 ms antes de tiempo (muy desviada)
  - tiempo 2.5 · Do3: no se tocó
  - tiempo 3 · Do#4: se tocó pero no está en la partitura
  - tiempo 3.5 · La3: 68 ms antes de tiempo
  - tiempo 4 · Sol#3: se tocó pero no está en la partitura
  - tiempo 4 · Fa3: 57 ms antes de tiempo
  - tiempo 4 · Fa4: 128 ms tarde
  - tiempo 4 · La4: 97 ms antes de tiempo
  - tiempo 4 · Re4: se tocó pero no está en la partitura
  - tiempo 4.5 · Do3: 158 ms antes de tiempo
Compás 8:
  - tiempo 1 · La3: 64 ms antes de tiempo
  - tiempo 2 · Sol4: no se tocó
  - tiempo 2.5 · Re3: 73 ms antes de tiempo
  - tiempo 3.5 · Do3: 52 ms tarde
  - tiempo 4 · Mi4: 55 ms tarde
  - tiempo 4 · Sol4: 70 ms antes de tiempo
  - tiempo 4 · Do5: 88 ms tarde
Compás 9:
  - tiempo 1 · Re#3: se tocó pero no está en la partitura
  - tiempo 1 · Do3: no se tocó
  - tiempo 1.5 · Sol3: 73 ms antes de tiempo
  - tiempo 1.5 · La#4: no se tocó
  - tiempo 3.5 · Mi3: 110 ms tarde
  - tiempo 4 · Do4: 207 ms antes de tiempo (muy desviada)
Compás 10:
  - tiempo 1 · Do3: no se tocó
  - tiempo 1.5 · Do5: se tocó pero no está en la partitura
  - tiempo 2.5 · Mi3: 108 ms tarde
  - tiempo 3 · Do#4: se tocó pero no está en la partitura
Compás 11:
  - tiempo 1 · Do3: 87 ms tarde
  - tiempo 2 · La3: 53 ms antes de tiempo
  - tiempo 3 · La4: no se tocó
  - tiempo 3.5 · Do4: 104 ms antes de tiempo
  - tiempo 3.5 · Do5: no se tocó
  - tiempo 4 · La4: no se tocó
Compás 12:
  - tiempo 1.5 · La#3: 62 ms tarde
  - tiempo 2 · Do#5: se tocó pero no está en la partitura
  - tiempo 2.5 · Fa#5: se tocó pero no está en la partitura
  - tiempo 3 · Re4: 52 ms antes de tiempo
  - tiempo 3 · Re5: 65 ms antes de tiempo
  - tiempo 4 · Fa4: no se tocó
Compás 13:
  - tiempo 2 · Re#5: se tocó pero no está en la partitura
  - tiempo 2 · La#4: 66 ms tarde
  - tiempo 2.5 · Do3: 109 ms antes de tiempo
  - tiempo 4 · Do4: 150 ms antes de tiempo
  - tiempo 4 · Re4: se tocó pero no está en la partitura
  - tiempo 4 · Fa4: 57 ms antes de tiempo
  - tiempo 4 · La4: no se tocó
  - tiempo 4.5 · Do5: se tocó pero no está en la partitura
```

## Lo que realmente pasó (etiquetas de la simulación)

```
Ejercicio a 54 BPM en 4/4. Notas escritas: 156.
  Bien: 75 · No tocadas: 24 · De más: 18 · Fuera de tiempo: 57 (21 tarde, 36 antes)
Compás 1:
  - tiempo 2.5 · Do4: no se tocó
  - tiempo 3 · La3: no se tocó
  - tiempo 3.5 · Do4: 224 ms antes de tiempo (muy desviada)
  - tiempo 4 · Fa4: no se tocó
Compás 2:
  - tiempo 2.5 · Fa4: 71 ms antes de tiempo
  - tiempo 2.5 · La#4: 97 ms antes de tiempo
  - tiempo 4 · La4: 60 ms antes de tiempo
  - tiempo 4 · Do5: no se tocó
  - tiempo 4.5 · Sol4: se tocó pero no está en la partitura
  - tiempo 4.5 · La4: no se tocó
  - tiempo 4.5 · Do5: 261 ms tarde (muy desviada)
Compás 3:
  - tiempo 1.5 · La#3: 217 ms tarde (muy desviada)
  - tiempo 2 · Mi4: no se tocó
  - tiempo 3.5 · La3: 111 ms tarde
  - tiempo 4 · Do4: 169 ms tarde
  - tiempo 4.5 · Do3: 67 ms tarde
  - tiempo 4.5 · Fa4: 122 ms antes de tiempo
Compás 4:
  - tiempo 2 · La4: se tocó pero no está en la partitura
  - tiempo 2 · La#3: se tocó pero no está en la partitura
  - tiempo 2 · Do4: 166 ms antes de tiempo
  - tiempo 2 · Sol4: 59 ms tarde
  - tiempo 3 · Sol4: 280 ms antes de tiempo (muy desviada)
  - tiempo 3.5 · Do3: 105 ms antes de tiempo
  - tiempo 4 · Mi4: no se tocó
  - tiempo 4.5 · La#4: se tocó pero no está en la partitura
  - tiempo 4.5 · Mi4: 98 ms antes de tiempo
  - tiempo 4.5 · Sol4: 62 ms tarde
  - tiempo 4.5 · Do5: no se tocó
Compás 5:
  - tiempo 1.5 · Fa3: no se tocó
  - tiempo 2 · Do4: 162 ms antes de tiempo
  - tiempo 2 · Do5: se tocó pero no está en la partitura
  - tiempo 2 · Sol3: se tocó pero no está en la partitura
  - tiempo 2.5 · Fa4: 60 ms antes de tiempo
Compás 6:
  - tiempo 1.5 · La#3: 178 ms antes de tiempo
  - tiempo 2 · Re4: 184 ms antes de tiempo
  - tiempo 2 · Re5: 66 ms antes de tiempo
  - tiempo 2.5 · Fa4: 64 ms antes de tiempo
  - tiempo 3 · Re4: 131 ms tarde
  - tiempo 4 · La4: 273 ms antes de tiempo (muy desviada)
  - tiempo 4 · Do5: 66 ms antes de tiempo
  - tiempo 4.5 · Fa4: 50 ms tarde
  - tiempo 4.5 · La4: no se tocó
  - tiempo 4.5 · Do5: no se tocó
Compás 7:
  - tiempo 2 · Do5: 213 ms antes de tiempo (muy desviada)
  - tiempo 2.5 · Do3: no se tocó
  - tiempo 3 · Do#4: se tocó pero no está en la partitura
  - tiempo 3 · La#3: 62 ms antes de tiempo
  - tiempo 4 · Sol#3: se tocó pero no está en la partitura
  - tiempo 4 · Fa3: 63 ms antes de tiempo
  - tiempo 4 · Fa4: 107 ms tarde
  - tiempo 4 · La4: 72 ms antes de tiempo
  - tiempo 4 · Re4: se tocó pero no está en la partitura
  - tiempo 4.5 · Do3: 209 ms antes de tiempo (muy desviada)
Compás 8:
  - tiempo 1 · Mi4: se tocó pero no está en la partitura
  - tiempo 2 · Sol4: no se tocó
  - tiempo 2.5 · Re3: 76 ms antes de tiempo
  - tiempo 4 · Sol4: 100 ms antes de tiempo
  - tiempo 4 · Do5: 76 ms tarde
  - tiempo 4.5 · Sol4: 107 ms tarde
Compás 9:
  - tiempo 1 · Re#3: se tocó pero no está en la partitura
  - tiempo 1 · Do3: no se tocó
  - tiempo 1.5 · Sol3: 159 ms antes de tiempo
  - tiempo 1.5 · La#4: no se tocó
  - tiempo 2.5 · Mi4: no se tocó
  - tiempo 3.5 · Mi3: 95 ms tarde
  - tiempo 4 · Do4: 163 ms antes de tiempo
  - tiempo 4.5 · La#3: 247 ms antes de tiempo (muy desviada)
Compás 10:
  - tiempo 1 · Do3: no se tocó
  - tiempo 1.5 · Do5: se tocó pero no está en la partitura
  - tiempo 2.5 · Mi3: 116 ms tarde
  - tiempo 3 · Do#4: se tocó pero no está en la partitura
  - tiempo 3 · Si3: 55 ms tarde
  - tiempo 3 · Fa4: 54 ms tarde
Compás 11:
  - tiempo 1 · Do3: 90 ms tarde
  - tiempo 2 · La3: 101 ms antes de tiempo
  - tiempo 2.5 · La3: 205 ms antes de tiempo (muy desviada)
  - tiempo 3 · La4: no se tocó
  - tiempo 3.5 · Do4: 61 ms antes de tiempo
  - tiempo 3.5 · Do5: no se tocó
  - tiempo 4.5 · Fa4: 170 ms tarde
  - tiempo 4.5 · La4: no se tocó
Compás 12:
  - tiempo 2 · Do#5: se tocó pero no está en la partitura
  - tiempo 2.5 · Fa4: no se tocó
  - tiempo 2.5 · Fa5: 91 ms antes de tiempo
  - tiempo 3 · Re5: 66 ms antes de tiempo
  - tiempo 4 · Fa4: no se tocó
  - tiempo 4.5 · Fa4: 121 ms tarde
  - tiempo 4.5 · La4: 274 ms tarde (muy desviada)
Compás 13:
  - tiempo 2 · Re#5: se tocó pero no está en la partitura
  - tiempo 2 · La#4: no se tocó
  - tiempo 2.5 · Do3: 291 ms antes de tiempo (muy desviada)
  - tiempo 2.5 · Do5: 65 ms antes de tiempo
  - tiempo 3 · Re4: se tocó pero no está en la partitura
  - tiempo 4 · Do4: 170 ms antes de tiempo
  - tiempo 4 · Re4: se tocó pero no está en la partitura
  - tiempo 4 · Fa4: 56 ms antes de tiempo
  - tiempo 4.5 · Do5: se tocó pero no está en la partitura
  - tiempo 4.5 · Fa4: 88 ms tarde
  - tiempo 4.5 · La4: no se tocó
```
