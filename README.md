# Asistente de ritmo para piano con Deep Learning

Proyecto del curso de Deep Learning (UPAO, Ingeniería de Sistemas e IA). El asistente compara lo que toca
un estudiante de piano (video del teclado + audio) con la partitura del ejercicio y le dice qué tecla falló,
en qué compás y por cuántos milisegundos se desvió.

- **Entrada por paso de 40 ms:** video (V2N congelado, 88 valores) + audio (CRNN de ByteDance congelada, 88)
  + partitura (piano-roll, 88) = 264. Ventanas de 50 pasos (2 s).
- **Red nueva:** LayerNorm, Linear, GRU bidireccional y dos cabezas: estado por tecla (sin nota, correcta,
  omitida, agregada) y desviación en ms.
- Contexto completo y decisiones: [`CLAUDE.md`](CLAUDE.md). Bitácora de experimentos:
  [`docs/EXPERIMENTOS.md`](docs/EXPERIMENTOS.md).

## Uso rápido

```bash
pip install -e .            # en Colab: pip install -e . --no-deps (torch ya viene instalado)
pytest -q                   # pruebas en CPU, sin datos
python -m asistente.experimento configs/base.yaml                        # una corrida
python -m asistente.experimento --barrido configs/E01_ablacion_ramas.yaml # variantes x semillas
python -m asistente.resumen E01_ablacion_ramas                           # tabla de resultados
python scripts/calibrar_detectores.py                                     # calidad de los detectores simulados
python scripts/descargar_partituras.py                                     # partituras de iniciación (Mutopia)
python -m asistente.reevaluar configs/E21_avisos_red.yaml --resultados resultados  # reevaluar redes guardadas
```

En Colab (con GPU): abrir `notebooks/Experimentos_colab.ipynb`. Clona la rama, descarga los datos a Drive
(partituras de Mutopia y MAESTRO; PianoVAM se baja solo), corre E17 a E21 con 3 semillas (`--saltar-hechas`
retoma si Colab se desconecta) y descarga el registro. Para sumarlo al repositorio:
`python scripts/unir_registros.py experimentos_colab.csv`.

## Datos y licencias

- PianoVAM (`PianoVAM/PianoVAM_v1` en Hugging Face): CC BY-NC 4.0, uso no comercial. No se sube al repositorio.
- Pesos de V2N: CC BY 4.0 (citar a Kim et al., ISMIR 2026). Revisar la licencia de la CRNN de ByteDance antes
  de redistribuir sus pesos.
- Mientras no haya grabaciones de estudiantes, los errores son simulados y las grabaciones del modo `sintetica`
  son artificiales: sus números sirven para comparar métodos, no como resultado final.

## Ramas

`main` (estable) ← `develop` (integración) ← `feature/*`, `docs/*`, `fix/*`. Experimentos en `exp/AAAA-MM-DD-idea`.
Commits en español con prefijo (`feat:`, `fix:`, `exp:`, `docs:`, `test:`). Detalle en `CLAUDE.md`, sección 12.
