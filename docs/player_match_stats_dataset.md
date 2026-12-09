# Dataset ampliado de jugadores

`src/build_player_dataset.py` reutiliza la configuración y la transformación de
`src/etl.py` y aplica sin cambios `clean_sample_frame` de `src/clean_sample.py`.
Las reglas de participación y conciliación de goles siguen documentadas en
[la limpieza de la muestra](sample_player_match_stats_cleaning.md).

Solo se seleccionan fixtures finalizados del CSV local sin JSON en caché, en el
orden del CSV. Se permiten como máximo 40 llamadas por ejecución, sin reintentos,
espaciadas al menos 6,5 segundos. No se consultan `/status` ni otros endpoints.
Cada respuesta se guarda completa inmediatamente en `data/raw/player_stats/`.
Los JSON existentes se validan y se reutilizan, aunque estén vacíos; si están
dañados, se informa del error sin volver a descargarlos.

Para añadir un lote nuevo (consume hasta 20 peticiones):

```powershell
.\.venv\Scripts\python.exe src/build_player_dataset.py --new-fixtures 20
```

Para reconstruir el dataset usando toda la caché, sin gastar peticiones:

```powershell
.\.venv\Scripts\python.exe src/build_player_dataset.py
```

El resultado limpio es `data/processed/player_match_stats_clean.csv`. También
se guarda el combinado antes de limpiar, la auditoría, la conciliación por equipo
y `player_match_stats_summary.json`. Las muestras anteriores se conservan.

El resumen distingue filas jugador-partido de jugadores únicos. El porcentaje
de `scored` desconocido usa como denominador los participantes del dataset limpio.
Los desconocidos se conservan; no se convierten en etiquetas negativas. Los
autogoles o datos incompletos pueden impedir conciliar un marcador y no se
determina su causa con estos archivos. Las reglas son preliminares y se mantienen
para explorar los datos; todavía no se entrena ningún modelo.

Para ampliar por jornadas completas consecutivas y mantener continuidad real por
fecha, incluidos los partidos adelantados que resulten imprescindibles:

```powershell
.\.venv\Scripts\python.exe src/build_player_dataset.py --new-fixtures 40 --complete-rounds
.\.venv\Scripts\python.exe src/prepare_ml_dataset.py
```

El plan se guarda antes de descargar en `player_stats_expansion_plan.json`.
El presupuesto es un máximo: no se empieza otra jornada si no cabe entera con
todos los partidos previos necesarios para cerrar los huecos cronológicos.
El orden de descarga es jornada/fecha; las features siempre se ordenan por la fecha
real del encuentro. En este calendario, completar las jornadas 1–6 requiere además
dos adelantos de la jornada 7 para no omitir partidos anteriores a la última fecha.
Por eso el lote desde 25 fixtures requiere 37 nuevos, no 35 ni 40.

`ml_dataset_summary.json` distingue el porcentaje de filas con alguna feature de
últimos 3 disponible, con todas disponibles y la disponibilidad de cada feature.
Tres apariciones previas no garantizan valores: los nulos originales y las
etiquetas desconocidas se siguen conservando.
