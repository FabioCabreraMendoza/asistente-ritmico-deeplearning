"""Constantes fijas del diseño (no son hiperparámetros: no cambian entre experimentos)."""

N_TECLAS = 88
LA0 = 21  # número MIDI de la tecla 1 (La0)
CLASES = ["sin nota", "correcta", "omitida", "agregada"]
SIN_NOTA, CORRECTA, OMITIDA, AGREGADA = 0, 1, 2, 3

# Columnas de la entrada por paso: video | audio | partitura (88 cada una, 264 en total)
RAMAS = {"video": slice(0, 88), "audio": slice(88, 176), "partitura": slice(176, 264), "pulso": slice(264, 266)}
N_ENTRADA = 3 * N_TECLAS
# Rama opcional "pulso" (2 valores: clic del metrónomo e inicio de compás, desde el BPM y el compás de la
# partitura). Solo existe si "pulso" está en modelo.entradas; entonces la entrada es de 266.
N_PULSO = 2

# La desviación se guarda en unidades de 100 ms (positivo = tarde), igual que en el notebook.
UNIDAD_DEV_MS = 100.0

NOMBRES_NOTA = ["Do", "Do#", "Re", "Re#", "Mi", "Fa", "Fa#", "Sol", "Sol#", "La", "La#", "Si"]
