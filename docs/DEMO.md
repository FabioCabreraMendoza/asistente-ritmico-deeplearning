# Demostración del asistente

Dos demos con un integrante tocando el **Minueto en Sol** (BWV Anh. 114, Mutopia `anna-magdalena-04`, dominio
público). Tocar la versión de Mutopia: de corrido, 32 compases, **sin repeticiones y sin adornos** (su MIDI no los
trae). Las grabaciones no se suben al repositorio.

| | Demo grabada (`scripts/demo_propia.py`) | Demo en vivo (`scripts/demo_vivo.py`) |
|---|---|---|
| Entradas | Video (webcam cenital) por **V2N** y audio por la **CRNN**, más la partitura: el sistema completo | El **MIDI del teclado** por USB en lugar de video y audio, más la partitura: **simplificación** |
| Red | La afinada de E27 (detectores reales) | Por defecto ninguna: la regla con el posprocesado de E22-E24, que en valid da mejores avisos con entradas limpias (0.802 contra 0.770 de la red de `configs/demo_midi.yaml`) |
| Cuándo se ven los avisos | Al terminar: reporte, figura y clip con los avisos sobre el video | Mientras se toca, con 2 a 3 s de retraso |
| Dónde corre | Colab con GPU (parte 1.2 del cuaderno) | La computadora con el teclado (la red corre en CPU) |
| Qué demuestra | Que el diseño completo funciona con un pianista real | Cómo lo vería el estudiante al practicar |

## Demo en vivo

```bash
pip install -e . pretty_midi mido python-rtmidi sounddevice opencv-python
python scripts/demo_vivo.py --listar
python scripts/demo_vivo.py --partitura <ruta>/anna-magdalena-04.mid --bpm 72
```

En Windows, `scripts\demo_vivo.bat` hace lo mismo con doble clic: pide el nombre de la toma y espera a que
empieces a grabar con el teléfono (`scripts\demo_vivo.bat toma1 --asio` para pasarle opciones).

Python 3.10 a 3.12 (con 3.13 puede no haber `python-rtmidi` precompilado). Sin teclado, para probar:
`--simular <un MIDI tocado> --rapido 3`. El retraso de la salida de audio que informa el sistema se descuenta solo;
si aun así todas las notas salen "tarde" por una cantidad parecida (el reporte lo sugiere al final), subir
`--adelanto-clic` (en ms). En Windows con ASIO4ALL, `--asio` saca el clic por ASIO (menos retraso; `--listar
--asio` muestra las salidas y `--audio` elige una). Si se entra un pulso antes o después, casi todo sale como error: el reporte lo avisa. Para mostrar la red en lugar de la regla (requiere `pip install torch`): `--modelo <carpeta de la red demo_midi>` (config.yaml + modelo_*.pt).

1. El asistente toca un compás de cuenta (3 clics; el primero, agudo) y la ventana muestra "Cuenta: 1, 2, 3". Se
   entra en el clic agudo siguiente, el compás 1.
2. La ventana muestra la partitura avanzando (gris), lo tocado (oscuro) y los avisos (círculos): rojo = no se tocó,
   naranja = de más, azul = tarde, morado = antes. Abajo, los últimos avisos con compás y tiempo.
3. Al terminar, el reporte completo queda en la terminal y en `demo_vivo/reporte.md`, y lo tocado en
   `demo_vivo/tocado.mid`.

**Por qué hay retraso:** el asistente decide sobre ventanas de 2 s que se cierran cada 1 s, las de la red
bidireccional (la regla usa el mismo esquema, para que las dos se vean igual). Como un profesor que escucha la frase
completa antes de corregir. Para avisar nota por nota haría falta una red que
solo mire el pasado (E02: GRU causal, 0.677 contra 0.714) y entrenarla de nuevo.

**Qué decir en la defensa:** en vivo, el video y el audio se reemplazan por el MIDI del teclado, porque V2N y la CRNN
también miran hacia adelante y la CRNN trabaja con trozos de 10 s. Con el MIDI, las entradas son perfectas y una regla
ya basta: en valid da mejores avisos que una red entrenada para eso (0.802 contra 0.770). La red hace falta cuando
las entradas tienen errores, como las de la cámara y el micrófono: con V2N y la CRNN reales, la regla da 0.489 y la
red afinada 0.902 (E27, test). La demo grabada muestra ese sistema completo. Detalle en `EXPERIMENTOS.md`.

## Demo grabada

Ver la parte 1.2 del cuaderno de Colab (`notebooks/Asistente_ritmo.ipynb`): archivos de la toma, encuadre (las 4 esquinas del teclado), prueba de
los detectores con 15 s y reporte de la toma final. La webcam va arriba, mirando hacia abajo, con todo el teclado
horizontal, como en PianoVAM. Sin trípode, otra persona puede sostener la cámara (o el teléfono): cada cuadro se
lleva solo al encuadre del segundo 5, donde se leyeron las esquinas (homografía con puntos ORB del teclado). Probado
con un clip de PianoVAM sacudido a propósito (hasta ~60 px): F1 de V2N 0.943 quieto, 0.196 sacudido y 0.932
estabilizado. Lo que no se corrige es que el teclado se salga del cuadro. Se graba a la vez el MIDI del teclado: es la respuesta exacta de lo que se tocó y
permite contar cuántos errores encontró el asistente.
