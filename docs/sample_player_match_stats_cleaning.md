# Limpieza de la muestra de jugadores

Proceso local, sin peticiones API. El CSV original y los cinco JSON no se modifican. Se comprobó igualdad de todos los valores CSV/JSON antes de limpiar.

## Participación

`played=1`: minutes > 0. `played=0`: suplente, minutes nulo o cero, sin valoración ni conteos positivos de actividad. Es una clasificación apoyada en el patrón de los JSON, no una confirmación mediante eventos de sustitución. Un cero en tarjetas/penaltis no demuestra participación. Otros casos quedan con played nulo como dudosos. La muestra limpia solo incluye played=1.

## Nulos y objetivo

Los JSON contienen null explícitos; eso por sí solo no confirma un cero. Solo se completan goals nulos de participantes cuando la suma de goles individuales conocidos coincide con el marcador del equipo (o el equipo marcó cero), todos sus registros tienen participación clasificada y el partido terminó sin tanda de penaltis. La conciliación es evidencia suficiente para esta etiqueta preliminar, no una regla general para futuras descargas. Se marca cada imputación con goals_imputed_zero.

No se completan minutes, assists, shots_total, shots_on, passes_total, passes_key, tackles_total, interceptions, duels_total, duels_won ni otros conteos: no hay evidencia independiente suficiente. assists y tarjetas ya tienen ceros explícitos y no tienen nulos entre participantes. rating y passes_accuracy también conservan los nulos.

`scored=1`: participante con goals > 0; `scored=0`: participante con goals=0 explícito o conciliado; desconocido si no participó o si los goles siguen sin confirmarse. Los marcadores suman 13 goles y los registros individuales conocidos 10. Las discrepancias podrían corresponder a autogoles o datos incompletos; no se determina su causa con los archivos disponibles.

## Resumen

```text
Filas originales: 223
Jugadores que participaron: 157
Jugadores descartados: 66
Suplentes sin participación: 66
Participación dudosa: 0
scored=0: 102; scored=1: 10; scored=NaN: 45
Porcentaje observado de goleadores sobre participantes: 6.37%
Porcentaje sobre etiquetas conocidas: 8.93%
Goles nulos completados con cero: 102
```

El porcentaje sobre todos los participantes usa solo goleadores confirmados; con etiquetas desconocidas no debe interpretarse como prevalencia exacta. El porcentaje sobre etiquetas conocidas usa un denominador diferente.

## Conciliación por fixture y equipo

```text
 fixture_id  team_id  team_goals  known_player_goals  zero_imputation_allowed
    1208494      531           1                 1.0                     True
    1208494      546           1                 1.0                     True
    1208495      543           1                 1.0                     True
    1208495      547           1                 1.0                     True
    1208497      534           2                 1.0                    False
    1208497      536           2                 1.0                    False
    1208501      538           2                 2.0                     True
    1208501      542           1                 1.0                     True
    1208502      537           1                 1.0                     True
    1208502      727           1                 NaN                    False
```

## Análisis de nulos

```text
               nulos_original  nulos_participantes_antes  nulos_limpio
minutes                    66                          0             0
goals                     213                        147            45
assists                    66                          0             0
shots_total               159                         93            93
shots_on                  191                        125           125
passes_total               69                          3             3
passes_key                159                         93            93
tackles_total             135                         69            69
interceptions             167                        101           101
duels_total                83                         17            17
duels_won                  93                         27            27
yellow_cards                0                          0             0
red_cards                   0                          0             0
```

## Nulos restantes, todas las columnas

```text
fixture_id                0
team_id                   0
team_name                 0
player_id                 0
player_name               0
position                  0
rating                    4
captain                   0
substitute                0
minutes                   0
goals                    45
assists                   0
shots_total              93
shots_on                125
passes_total              3
passes_key               93
passes_accuracy           4
tackles_total            69
interceptions           101
duels_total              17
duels_won                27
fouls_drawn              76
fouls_committed          76
yellow_cards              0
red_cards                 0
penalty_scored            0
penalty_missed            0
played                    0
participation_reason      0
goals_imputed_zero        0
scored                   45
```

El CSV sample_player_match_stats_audit.csv conserva las 223 filas con played, scored, motivo de participación e indicador de imputación para revisión.

Reproducir: `python src/clean_sample.py`. No realiza consultas de red.
