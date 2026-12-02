# E17_escala_partituras

Generado con `asistente.resumen.tabla` a partir de `registro/experimentos.csv`. Media ± desviación estándar entre semillas, conjunto valid.

## Colab con GPU (Tesla T4, torch 2.14.1+cu130), 3 semillas

La regla no usa GPU: sus 3 semillas corrieron en CPU en la misma sesión de Colab.

| variante | semillas | F1 macro | F1 correcta | F1 omitida | F1 agregada | F1 avisos | MAE desviadas (ms) | MAE todas (ms) | F1 avisos por nota (híbrido) | MAE desviadas híbrido (ms) | parámetros | commit |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| regla | 3 | 0.598 ± 0.000 | 0.878 ± 0.000 | 0.437 ± 0.000 | 0.477 ± 0.000 | 0.373 ± 0.000 | 61.7 ± 0.0 | 31.9 ± 0.0 | - | - | 0 | f35cda2 |
| partituras_24 | 3 | 0.764 ± 0.003 | 0.907 ± 0.002 | 0.687 ± 0.016 | 0.698 ± 0.013 | 0.529 ± 0.011 | 62.8 ± 0.6 | 35.2 ± 0.1 | 0.619 ± 0.008 | 61.7 ± 0.0 | 1083592 | f35cda2 |
| partituras_56 | 3 | 0.800 ± 0.004 | 0.916 ± 0.001 | 0.742 ± 0.004 | 0.743 ± 0.010 | 0.575 ± 0.004 | 54.8 ± 1.2 | 31.4 ± 0.3 | 0.640 ± 0.005 | 61.7 ± 0.0 | 1083592 | f35cda2 |
| partituras_112 | 3 | 0.817 ± 0.001 | 0.922 ± 0.002 | 0.768 ± 0.005 | 0.762 ± 0.005 | 0.615 ± 0.000 | 48.7 ± 1.6 | 28.0 ± 0.4 | 0.649 ± 0.005 | 61.7 ± 0.0 | 1083592 | f35cda2 |

## CPU (torch 2.15), 2 semillas: primera versión

| variante | semillas | F1 macro | F1 correcta | F1 omitida | F1 agregada | F1 avisos | MAE desviadas (ms) | MAE todas (ms) | F1 avisos por nota (híbrido) | MAE desviadas híbrido (ms) | parámetros | commit |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| regla | 2 | 0.598 ± 0.000 | 0.878 ± 0.000 | 0.437 ± 0.000 | 0.477 ± 0.000 | 0.373 ± 0.000 | 61.7 ± 0.0 | 31.9 ± 0.0 | - | - | 0 | e2a88f8 |
| partituras_24 | 2 | 0.764 ± 0.001 | 0.909 ± 0.001 | 0.690 ± 0.013 | 0.694 ± 0.018 | 0.531 ± 0.003 | 60.6 ± 1.2 | 35.2 ± 0.2 | 0.621 ± 0.002 | 61.7 ± 0.0 | 1083592 | 839836b |
| partituras_56 | 2 | 0.806 ± 0.006 | 0.916 ± 0.001 | 0.737 ± 0.009 | 0.765 ± 0.008 | 0.576 ± 0.002 | 54.0 ± 0.6 | 31.3 ± 0.3 | 0.647 ± 0.004 | 61.7 ± 0.0 | 1083592 | c1f0c0a,d07b584 |
| partituras_112 | 2 | 0.819 ± 0.004 | 0.922 ± 0.000 | 0.772 ± 0.017 | 0.763 ± 0.004 | 0.612 ± 0.004 | 49.2 ± 2.3 | 28.2 ± 0.9 | 0.655 ± 0.005 | 61.7 ± 0.0 | 1083592 | c1f0c0a |
