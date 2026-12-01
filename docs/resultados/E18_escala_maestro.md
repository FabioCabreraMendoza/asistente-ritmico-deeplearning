# E18_escala_maestro

Generado con `asistente.resumen.tabla` a partir de `registro/experimentos.csv`. Media ± desviación estándar entre semillas, conjunto valid.

## Colab con GPU (Tesla T4, torch 2.14.1+cu130), 3 semillas

`pv_maestro_96` solo se corrió en GPU.

| variante | semillas | F1 macro | F1 correcta | F1 omitida | F1 agregada | F1 avisos | MAE desviadas (ms) | MAE todas (ms) | F1 avisos por nota (híbrido) | MAE desviadas híbrido (ms) | parámetros | commit |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| pv_maestro_12 | 3 | 0.702 ± 0.006 | 0.885 ± 0.007 | 0.689 ± 0.014 | 0.532 ± 0.012 | 0.505 ± 0.010 | 97.4 ± 0.9 | 30.3 ± 0.3 | 0.629 ± 0.013 | 66.2 ± 0.0 | 1083592 | f35cda2 |
| pv_maestro_24 | 3 | 0.733 ± 0.009 | 0.903 ± 0.002 | 0.754 ± 0.013 | 0.542 ± 0.019 | 0.569 ± 0.014 | 86.1 ± 1.7 | 26.6 ± 0.8 | 0.658 ± 0.009 | 66.2 ± 0.0 | 1083592 | 06041e3 |
| pv_maestro_48 | 3 | 0.756 ± 0.006 | 0.912 ± 0.002 | 0.782 ± 0.024 | 0.574 ± 0.009 | 0.626 ± 0.001 | 76.3 ± 1.8 | 21.9 ± 0.6 | 0.680 ± 0.002 | 66.2 ± 0.0 | 1083592 | 06041e3 |
| pv_maestro_96 | 3 | 0.780 ± 0.004 | 0.927 ± 0.002 | 0.805 ± 0.006 | 0.607 ± 0.005 | 0.681 ± 0.016 | 67.0 ± 1.9 | 18.2 ± 0.7 | 0.686 ± 0.012 | 66.2 ± 0.0 | 1083592 | 06041e3 |

## CPU (torch 2.15), 2 semillas: primera versión

| variante | semillas | F1 macro | F1 correcta | F1 omitida | F1 agregada | F1 avisos | MAE desviadas (ms) | MAE todas (ms) | F1 avisos por nota (híbrido) | MAE desviadas híbrido (ms) | parámetros | commit |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| pv_maestro_12 | 2 | 0.705 ± 0.006 | 0.889 ± 0.003 | 0.711 ± 0.016 | 0.516 ± 0.001 | 0.507 ± 0.015 | 95.7 ± 0.3 | 30.4 ± 1.1 | 0.638 ± 0.002 | 66.2 ± 0.0 | 1083592 | 839836b |
| pv_maestro_24 | 2 | 0.726 ± 0.001 | 0.899 ± 0.001 | 0.741 ± 0.003 | 0.539 ± 0.002 | 0.578 ± 0.000 | 82.6 ± 0.3 | 25.4 ± 0.5 | 0.657 ± 0.012 | 66.2 ± 0.0 | 1083592 | a35fadb,c1f0c0a |
| pv_maestro_48 | 2 | 0.755 ± 0.006 | 0.911 ± 0.001 | 0.794 ± 0.019 | 0.559 ± 0.001 | 0.612 ± 0.022 | 81.3 ± 3.1 | 23.6 ± 2.3 | 0.689 ± 0.019 | 66.2 ± 0.0 | 1083592 | a35fadb |
