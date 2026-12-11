# Selección de modelos para el transfer learning

Por qué V2N y la CRNN de ByteDance, y por qué no otros. Restricciones del curso: modelos **del dominio piano**
(no genéricos ni populares), de literatura revisada, **sin transformers** (no vistos en clase; GRU y LSTM sí), y
cortar un modelo ("frankenstein") solo como último recurso. La red además debía ser **discriminativa** y recibir lo
que se toca **y** la partitura.

## V2N (video)

- **Paper:** *Multi-Task Multi-Frame Visual Piano Transcription*, Kim, Sohn, Nam y Lerch, ISMIR 2026 (arXiv 2608.03419).
- **Código y pesos:** [github.com/yonghyunk1m/V2N](https://github.com/yonghyunk1m/V2N), release v0.1
  (`v2n_pianovam.safetensors`). Código MIT, pesos CC BY 4.0.
- **Arquitectura (~28.2 M parámetros):** ResNet-18 en gris sobre ventanas de 5 cuadros, 3 bloques convolucionales
  tomados de Conformer **sin autoatención** y 4 cabezas BiLSTM de 256.
- **Entrada:** el teclado enderezado por perspectiva, 800 × 144, gris, 25 cuadros por segundo.
- **Salidas:** inicio, fin y tecla hundida (*key hold*) por tecla, y velocidad. Usamos **key hold** (88 valores).
- **Entrenado con PianoVAM.** Publicado: F1 de cuadro 0.909. En nuestro test, 0.918.
- **Riesgo:** sus autores muestran que cae mucho al cambiar de estudio. Con nuestra cámara bajó a 0.47.

## CRNN de ByteDance (audio)

- **Paper:** Kong et al., *High-resolution Piano Transcription with Pedals by Regressing Onset and Offset Times*,
  2021 (arXiv 2010.01815).
- **Código y pesos:** paquete `piano_transcription_inference`; pesos en Zenodo (registro 4034264). Entrenamiento:
  [github.com/bytedance/piano_transcription](https://github.com/bytedance/piano_transcription).
- **Arquitectura (~20.2 M parámetros):** 4 submódulos (velocidad, inicio, cuadro, fin), cada uno con 4 bloques
  convolucionales (pooling solo en frecuencia), una capa de 768 y 2 biGRU de 256. No es causal.
- **Entrada:** audio a 16 kHz, log-mel de 229 bandas, paso de 10 ms.
- **Salida usada:** inicio de nota (`reg_onset_output`, 88 valores), de 100 a 25 pasos por segundo con el máximo de
  cada 4.
- **Entrenada con MAESTRO v2.** Publicado: F1 de inicios 0.967. En nuestro test, 0.969. Por eso nunca usamos el audio
  de MAESTRO.

## La partitura

Es simbólica y ya es una señal limpia: entra como piano-roll directo a nuestra GRU, sin modelo preentrenado. El
último recurso considerado fue el encoder de PianoTree VAE (Wang et al., ISMIR 2020), descartado porque es parte de
un modelo generativo, trabaja con segmentos de 8 tiempos y no se confirmó que tenga pesos publicados.

## Nuestra red

LayerNorm → Linear(264→256) → ReLU → Dropout 0.2 → GRU bidireccional de 256 → dos cabezas: estado por tecla (sin nota,
correcta, omitida, agregada) y desviación en ms. 1.08 M parámetros. La bidireccional ganó a la causal (0.714 contra
0.677, E02) a cambio de avisar al cerrar cada ventana de 2 s.

## Descartados

| Modelo | Por qué no |
|---|---|
| Video2Roll Net (Audeo) | usa autoatención; F1 56.4 %; un solo pianista; pesos sin licencia |
| hFT-Transformer, ViT visual | transformers |
| Sight to Sound | sin implementación oficial; una reimplementación generaliza mal (F1 28.04) |
| Onsets and Frames | código obsoleto (TensorFlow 1.15) |
| MidiBERT-Piano | BERT (transformer), 111 M parámetros |
| Transkun | transformer con semi-CRF; salida MIDI |
| Filtro visual de PianoVAM | MediaPipe Hands: detecta manos, no teclas |
| Agrawal y Dixon 2020 (CNN siamesa audio-partitura) | sintetiza la partitura a audio; sin código ni pesos confirmados |
| Dorfer et al. 2018 | usa la imagen de la partitura; sin el modelo publicado |

## Transfer learning

1. **Extracción de características:** V2N y la CRNN congelados; sus salidas se guardan en disco y solo se entrena
   nuestra red (lr 1e-3).
2. **Afinar nuestra red** con las salidas reales de los detectores (lr 1e-4, E27): gana a entrenarla desde cero
   (0.798 contra 0.756 de F1 macro en valid) y en test lleva los avisos de 0.882 a 0.902.
3. **No se afinaron V2N ni la CRNN:** ya rinden lo publicado, y afinarlos exigía pasar video y audio por ellos en
   cada paso de entrenamiento.
