# E08_pulso_metronomo

Generado por `python -m asistente.resumen`. Media ± desviación estándar entre semillas, conjunto valid.

| variante | semillas | F1 macro | F1 correcta | F1 omitida | F1 agregada | F1 avisos | MAE desviadas (ms) | MAE todas (ms) | parámetros | commit |
|---|---|---|---|---|---|---|---|---|---|---|
| regla | 3 | 0.700 ± 0.000 | 0.922 ± 0.000 | 0.513 ± 0.000 | 0.667 ± 0.000 | 0.431 ± 0.000 | 71.8 ± 0.0 | 21.1 ± 0.0 | 0 | 473d773 |
| sin_pulso | 3 | 0.714 ± 0.018 | 0.922 ± 0.003 | 0.656 ± 0.019 | 0.565 ± 0.040 | 0.400 ± 0.022 | 88.1 ± 3.7 | 35.2 ± 0.6 | 345672 | c2c9cca |
| con_pulso | 3 | 0.725 ± 0.027 | 0.924 ± 0.006 | 0.670 ± 0.019 | 0.582 ± 0.058 | 0.405 ± 0.059 | 88.8 ± 1.1 | 36.0 ± 2.1 | 345932 | c2c9cca |
| nino_sin_pulso | 3 | 0.608 ± 0.019 | 0.883 ± 0.005 | 0.557 ± 0.029 | 0.383 ± 0.062 | 0.257 ± 0.018 | 58.9 ± 4.0 | 40.5 ± 0.2 | 345672 | 4d5766f,91e72f4 |
| nino_con_pulso | 3 | 0.608 ± 0.012 | 0.887 ± 0.007 | 0.539 ± 0.036 | 0.396 ± 0.061 | 0.282 ± 0.014 | 62.0 ± 5.2 | 42.1 ± 2.8 | 345932 | 9b52f21 |
