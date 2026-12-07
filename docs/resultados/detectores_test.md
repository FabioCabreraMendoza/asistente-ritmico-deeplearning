# Detectores reales en el test de PianoVAM

Generado por `scripts/verificar_detectores.py --split test --n 9 --max-dur 180` (Colab, Tesla T4, commit `e0e82f1`).
V2N (video) y la CRNN de ByteDance (audio) contra el MIDI real de cada grabación, primeros 180 s.

| Grabación | Segundos | F1 video (*key hold*, umbral 0.5) | F1 audio (inicios, ±40 ms) | Desfase audio-video (ms) |
|---|---|---|---|---|
| 2024-02-14_19-55-17 | 180 | 0.932 | 0.956 | 0 |
| 2024-02-14_20-10-08 | 180 | 0.904 | 0.966 | -40 |
| 2024-02-15_20-17-26 | 180 | 0.881 | 0.953 | 0 |
| 2024-02-15_20-47-59 | 180 | 0.891 | 0.967 | 0 |
| 2024-02-17_21-44-37 | 178 | 0.953 | 0.961 | 0 |
| 2024-09-02_14-10-41 | 180 | 0.929 | 0.971 | 0 |
| 2024-09-02_21-04-45 | 180 | 0.947 | 0.959 | 0 |
| 2024-09-03_00-07-46 | 180 | 0.914 | 0.989 | 0 |
| 2024-09-03_00-44-45 | 180 | 0.913 | 0.995 | 0 |
| **media** | | **0.918** | **0.969** | 0 en 8 de 9 |

Publicado: V2N 0.909 de F1 de cuadro en el test de PianoVAM; CRNN 0.967 de F1 de onset en MAESTRO.
