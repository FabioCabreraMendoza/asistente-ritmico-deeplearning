# Ética e impacto del asistente de ritmo

Qué riesgos trae el asistente, para quién funciona peor, qué hicimos para mitigarlo y qué falta. Las cifras salen de
los experimentos (`docs/EXPERIMENTOS.md`); lo que es una propuesta o una estimación está marcado así.

## Resumen

| Riesgo | Quién lo sufre | Lo que ya hicimos | Lo que falta |
|---|---|---|---|
| El modelo se entrenó con adultos y el público son niños | niños, el público objetivo | se midió la caída (E05) y que mezclar datos de perfil niño la corrige casi por completo | grabaciones reales de niños, con consentimiento |
| Funciona peor con una cámara barata o mal ubicada | familias sin trípode ni buena cámara | el audio y el MIDI sostienen el resultado; la demo en vivo funciona solo con MIDI | afinar V2N con otras cámaras |
| Video de menores | niños y sus familias | no se grabó a ningún niño; la red solo ve el teclado enderezado | procesar en el dispositivo y borrar el video (propuesta) |
| Un aviso falso frustra o enseña mal | el estudiante | precisión 0.90 en test; un aviso como mucho por nota escrita | revisión del docente y avisos con nivel de confianza (propuesta) |
| Repertorio europeo y tempo fijo | estudiantes de música popular o tradicional | declarado como límite | partituras de repertorio peruano y tolerancias por estilo |
| Uso comercial de datos no comerciales | — | uso académico, licencias citadas | no vender el sistema con estos datos |

## 1. Equidad y sesgos

### Edad: entrenado con adultos, pensado para niños

- PianoVAM y MAESTRO son de pianistas adultos: en PianoVAM, la edad declarada (`P1_age`) es 20-29 o 30-39 años.
  No se grabó a niños porque no hubo permisos.
- **El sesgo se midió (E05).** La misma GRU baja de 0.714 de F1 macro con el perfil adulto a **0.544** con el
  perfil niño (más lento, menos regular, toca más suave). Entrenar con datos de los dos perfiles la sube a
  **0.600**, casi el techo de entrenar solo con niño (0.608). Mezclar datos parecidos al público objetivo es la
  mitigación que funciona; los aumentos genéricos (ruido, ganancia) no la reemplazan (0.548).
- Desde entonces, la configuración recomendada y los modelos de partituras (E17, E19) se entrenan mezclando los
  dos perfiles y se evalúan con el perfil niño (`configs/recomendado.yaml`: `perfil_train: mixto`).
- En test, con la configuración final, los avisos dan **0.662** en partituras con el perfil niño y **0.913** en
  PianoVAM (adultos, E25). La brecha no es solo por la edad, porque también cambian el repertorio y la fuente de
  datos, pero indica que el sistema todavía rinde peor con el público al que va dirigido.
- **Límite:** el perfil niño es una suposición de diseño (`sintetico.PERFILES`), no una medición. Lo que cerraría
  la brecha son grabaciones reales de niños. E27 muestra que alcanza con pocas: afinar la red con 24 grabaciones
  reales la llevó de 0.882 a 0.902 de avisos en test.

### Nivel del pianista

- PianoVAM tiene 70 grabaciones de nivel avanzado, 27 intermedio y 10 principiante. El test tiene 6, 2 y 1.
- Con una sola grabación de principiante en test, **no se puede medir de forma confiable** si el sistema rinde
  distinto por nivel. Queda como trabajo futuro, y es lo primero que habría que reportar con datos de niños.

### Cámara y equipo

- Con la cámara de PianoVAM, V2N da 0.918. Con nuestro piano y un teléfono en mano bajó a **0.47** (la mano
  derecha casi no se ve). El audio, en cambio, se sostuvo: 0.957 contra 0.969.
- Riesgo de equidad: quien tiene peor equipo recibe peores avisos. Mitigaciones:
  - Aun con ese video débil, la red afinada encontró los 8 errores reales de la toma (la regla sola daba 0.06 de F1).
  - Para cámara en mano, se estabiliza cada cuadro (en una prueba controlada V2N pasa de 0.196 a 0.932).
  - La demo en vivo funciona solo con el MIDI del teclado, sin cámara.

### Repertorio y cultura

- Las partituras son de Mutopia: Burgmüller, Czerny, Clementi, Schumann, el cuaderno de Anna Magdalena. Es
  repertorio clásico europeo. No hay música peruana ni latinoamericana.
- El asistente supone **tempo fijo**: un rubato expresivo o un ritmo de música popular tocado "a tiempo" para su
  estilo saldría como error. No juzga interpretación, solo pulso contra metrónomo.
- Propuesta: sumar partituras de repertorio local de iniciación y permitir tolerancias por estilo.

## 2. Privacidad y aspectos legales

### Video de menores

- La imagen de una persona es un dato personal. En el Perú, la Ley 29733 de Protección de Datos Personales y su
  reglamento (Decreto Supremo 016-2024-JUS) piden el consentimiento de los padres o tutores para tratar datos de
  menores; desde los 14 años el adolescente puede consentir, con la información en un lenguaje que entienda.
- **Lo que hicimos:**
  - No se grabó a ningún niño. La única grabación propia es de un integrante del equipo, adulto.
  - Ninguna grabación, video ni MIDI propio se sube al repositorio (`.gitignore`): quedan en el Drive del equipo.
  - **La red solo ve el teclado.** V2N recibe una franja de 800 × 144 en gris, enderezada al teclado; la cara, la
    habitación y las demás personas no entran al modelo (`docs/arquitectura.png`).
- **Propuesta para un uso real:**
  - Consentimiento escrito de los padres y, desde los 14 años, del estudiante, en lenguaje sencillo.
  - Procesar en el dispositivo y borrar el video al terminar; guardar solo el reporte.
  - Ofrecer el modo solo MIDI (sin cámara), que ya existe en la demo en vivo.

### Licencias

| Recurso | Licencia | Consecuencia |
|---|---|---|
| PianoVAM | CC BY-NC 4.0 | solo uso no comercial; no se redistribuye |
| MAESTRO v3 | CC BY-NC-SA 4.0 | solo uso no comercial; solo se usa el MIDI |
| Mutopia | dominio público o CC BY-SA | el reporte nombra la obra y su licencia |
| Pesos de V2N | CC BY 4.0 | se cita a sus autores |
| CRNN de ByteDance | revisar antes de redistribuir sus pesos | no se redistribuyen; se descargan de su fuente |

Un producto comercial tendría que reentrenarse con datos propios o con permiso de los autores.

## 3. Salud y bienestar del estudiante

- **Avisos falsos.** En test, la precisión es 0.90: 1 de cada 10 avisos marca un error que no ocurrió. En nuestra
  prueba con un teléfono, la precisión fue 0.35 (sobraron avisos de "tarde" chicos). Para un niño, un aviso falso
  puede frustrar o enseñarle a corregir lo que estaba bien.
- **Mitigaciones que ya están:** un aviso como mucho por nota escrita (E14: la precisión sube de 0.47 a 0.70 en el
  perfil niño); el reporte empieza con lo que salió bien ("Bien: 92"); se avisa solo desde 50 ms.
- **Propuesta:**
  - El asistente acompaña la práctica en casa; **no reemplaza al docente**, que revisa los reportes.
  - Mostrar pocos avisos por sesión y, en un uso real, solo los de mayor confianza.
- Fuera de alcance: postura, tensión de las manos y tiempo frente a la pantalla. El asistente no los mide.

## 4. Desarrollo sostenible

- **ODS 4, educación de calidad.** El problema que ataca el proyecto: los estudiantes practican sin docente
  entre clase y clase. El asistente les da retroalimentación concreta (tecla, compás y ms) en esa práctica.
- **ODS 10, reducción de las desigualdades.** Funciona con un teclado con USB-MIDI o con un teléfono, sin
  servidores propios. Riesgo: si solo rinde bien con buen equipo, aumenta la desigualdad (ver "Cámara y equipo").
- **Contexto global.** El repertorio, el idioma de los avisos (español) y el tempo fijo son decisiones locales;
  llevarlo a otro contexto exige revisar las tres.

### Uso eficiente de recursos

- **Transfer learning en vez de entrenar todo:** V2N (28.2 M parámetros) y la CRNN (20.2 M) se reutilizan
  congelados. Solo se entrena nuestra red, de **1.08 M** parámetros: unas 45 veces menos que los dos detectores.
- **Las salidas de los detectores se calculan una vez** y se guardan en disco; cada entrenamiento las reutiliza.
- **Mejoras sin reentrenar:** E21 a E24 cambiaron cómo se deciden los avisos con las mismas redes guardadas (los
  avisos en PianoVAM subieron de 0.731 a 0.861), en minutos y sin GPU.
- **No se afinaron V2N ni la CRNN:** ya rendían lo publicado, y afinarlos exigía pasar video y audio por ellos en
  cada paso de entrenamiento.
- La demo en vivo corre en la CPU de una computadora común.
- **Estimación** (no medida): E19 y E20 con 3 semillas tomaron unas 4 h 30 min en una T4, cuyo consumo máximo es
  70 W; la GPU sola gastó como mucho unos 0.3 kWh.

## 5. Responsabilidad profesional

- **Una línea base sin aprendizaje en cada experimento:** si una red no supera a la regla, no aporta.
- **Test se miró una sola vez por hito** (E25 y E27); todo se eligió en valid. Splits por grabación, nunca por
  ventana, para no inflar los números.
- **Reproducibilidad:** un YAML por experimento, semilla fija, 3 semillas por resultado y un registro con el
  commit, la versión de torch y la GPU de cada corrida.
- **Los resultados malos también se reportan:** la caída a 0.47 de V2N con otra cámara, la precisión de 0.35 en
  nuestra prueba y el corrimiento de reloj de unos 30 ms.

## 6. Trabajo futuro

1. Grabaciones reales de niños, con consentimiento, para afinar la red y medir la brecha de verdad.
2. Reportar el rendimiento por grupo: nivel, edad, tipo de cámara y repertorio.
3. Afinar V2N con otras cámaras y otros pianos.
4. Avisos con nivel de confianza y un modo "solo errores claros" para principiantes.
5. Repertorio peruano y latinoamericano de iniciación.
6. Alinear con DTW, para que repetir o saltar compases no se marque como error.
