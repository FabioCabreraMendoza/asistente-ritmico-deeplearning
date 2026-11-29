# E06_sincronizacion

Generado por `python -m asistente.resumen`. Media ± desviación estándar entre semillas, conjunto valid.

| variante | semillas | F1 macro | F1 correcta | F1 omitida | F1 agregada | F1 avisos | MAE desviadas (ms) | MAE todas (ms) | parámetros | commit |
|---|---|---|---|---|---|---|---|---|---|---|
| sincronizado | 3 | 0.714 ± 0.018 | 0.922 ± 0.003 | 0.656 ± 0.019 | 0.565 ± 0.040 | 0.400 ± 0.022 | 88.1 ± 3.7 | 35.2 ± 0.6 | 345672 | d59a88d |
| desfase80_sin_aumento | 3 | 0.676 ± 0.017 | 0.895 ± 0.004 | 0.654 ± 0.025 | 0.480 ± 0.046 | 0.281 ± 0.005 | 92.8 ± 1.8 | 37.6 ± 0.3 | 345672 | d59a88d |
| desfase80_con_aumento | 3 | 0.697 ± 0.021 | 0.906 ± 0.003 | 0.713 ± 0.029 | 0.473 ± 0.061 | 0.310 ± 0.014 | 94.8 ± 3.6 | 37.1 ± 0.4 | 345672 | cba1c73,d59a88d |
| sincronizado_con_aumento | 3 | 0.721 ± 0.021 | 0.922 ± 0.004 | 0.707 ± 0.024 | 0.535 ± 0.067 | 0.393 ± 0.017 | 94.2 ± 2.6 | 37.5 ± 0.8 | 345672 | cba1c73 |
| regla_desfase80 | 3 | 0.625 ± 0.000 | 0.859 ± 0.000 | 0.472 ± 0.000 | 0.545 ± 0.000 | 0.307 ± 0.000 | 71.8 ± 0.0 | 21.1 ± 0.0 | 0 | cba1c73 |
