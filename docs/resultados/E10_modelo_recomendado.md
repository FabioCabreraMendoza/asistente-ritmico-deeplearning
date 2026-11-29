# E10_modelo_recomendado

Generado por `python -m asistente.resumen`. Media ± desviación estándar entre semillas, conjunto valid.

| variante | semillas | F1 macro | F1 correcta | F1 omitida | F1 agregada | F1 avisos | MAE desviadas (ms) | MAE todas (ms) | parámetros | commit |
|---|---|---|---|---|---|---|---|---|---|---|
| regla_adulto | 3 | 0.700 ± 0.000 | 0.922 ± 0.000 | 0.513 ± 0.000 | 0.667 ± 0.000 | 0.431 ± 0.000 | 71.8 ± 0.0 | 21.1 ± 0.0 | 0 | ee90ed1 |
| gru256_adulto | 3 | 0.787 ± 0.052 | 0.924 ± 0.005 | 0.735 ± 0.050 | 0.700 ± 0.120 | 0.458 ± 0.069 | 83.1 ± 16.1 | 33.3 ± 4.9 | 1083592 | 9b52f21,a864d7c |
| regla_nino | 3 | 0.613 ± 0.000 | 0.872 ± 0.000 | 0.407 ± 0.000 | 0.559 ± 0.000 | 0.297 ± 0.000 | 78.2 ± 0.0 | 34.1 ± 0.0 | 0 | a864d7c |
| gru256_mixto_a_nino | 3 | 0.679 ± 0.016 | 0.889 ± 0.009 | 0.644 ± 0.011 | 0.504 ± 0.055 | 0.346 ± 0.025 | 53.8 ± 6.6 | 37.4 ± 3.5 | 1083592 | a864d7c |
