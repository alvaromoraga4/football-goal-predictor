# Football Goal Predictor

Aplicación Python para predecir la probabilidad de que un jugador de fútbol marque en su próximo partido.

## MVP Dash

```powershell
.\.venv\Scripts\python.exe src/model.py
.\.venv\Scripts\python.exe app.py
```

La interfaz muestra una estimación retrospectiva del último registro de cada jugador,
condicionada a participar; no es un pronóstico en tiempo real. Requiere tres apariciones
previas, dos features conocidas y una última fila posterior al corte de entrenamiento.
Los paneles y gráficos también excluyen el partido objetivo y conservan los nulos.

El baseline usa Regresión Logística, mediana con indicadores de ausencia y escalado.
La selección de features (cobertura mínima del 20 %), imputación y ajuste usan solo
train. El test comprende el último 20 % de fechas únicas, sin dividir partidos.
Se eliminan etiquetas desconocidas y se usa un umbral fijo del 10 % para precision,
recall y F1, sin ajustarlo a test. ROC-AUC evalúa directamente las probabilidades.
La capacidad del baseline es limitada; sus resultados son exploratorios.

El pipeline ajustado solo en train se guarda en `models/goal_predictor.pkl`, junto
a `goal_predictor_metrics.json`. No se reajusta con test. Render carga el artefacto;
si falta o cambia la versión de scikit-learn, lo regenera con los CSV locales.
Incluye `data/processed/`, `assets/` y `models/` en el repositorio para desplegar.
No necesita `.env` ni llamadas API. `Procfile` y `render.yaml` se conservan.

Pruebas: `python -m unittest discover -s tests -v`.

## Rival hipotético y ranking

La interfaz ofrece los equipos de `laliga_teams.csv`. Para cada jugador conserva
su corte histórico propio y solo usa marcadores finalizados de días estrictamente
anteriores a ese corte. La fragilidad defensiva del rival se aproxima con los goles
encajados en sus últimos cinco partidos, suavizados con tres partidos virtuales de
la media de goles encajados por equipo en la liga hasta ese corte:

`factor = ((goles_encajados + 3 * media_liga) / (partidos + 3)) / media_liga`

Se limita el factor a `[0.5, 1.5]` y se aplica a las odds del baseline:
`p_ajustada = p * factor / (1 - p + p * factor)`. Sin historial válido, el factor es 1.
Es una heurística explícita, sin reentrenar ni calibrar el modelo; las métricas
mostradas siguen correspondiendo exclusivamente a la Regresión Logística sin ajuste.
No se modifican datasets ni se consulta la API. La exclusión del mismo día evita
incluir resultados de encuentros que aún podrían estar en juego.

El ranking calcula el mismo baseline y ajuste para cada jugador, excluye jugadores
del equipo rival y muestra su fecha de referencia. Las fechas pueden diferir: es
una comparación retrospectiva exploratoria, no una jornada futura común.
Las tarjetas y los gráficos usan hasta cinco apariciones anteriores al registro
objetivo; las medias ignoran valores desconocidos y los totales parciales llevan `*`.
La comparativa presenta goles, tiros y minutos con ejes separados para respetar unidades.

## Tecnologías principales

Dash y Plotly para la interfaz y los gráficos; pandas y NumPy para los datos; scikit-learn para el baseline. Gunicorn sirve la aplicación en Render.

## Estructura del repositorio

```text
football-goal-predictor/
|-- data/
|   |-- raw/
|   `-- processed/
|-- notebooks/
|-- src/
|   |-- __init__.py
|   |-- etl.py
|   |-- model.py
|   `-- graphics.py
|-- models/
|-- assets/
|-- tests/
|-- app.py
|-- requirements.txt
|-- Procfile
|-- render.yaml
|-- .gitignore
`-- README.md
```

`data/raw/` contiene datos originales y está excluida de Git. `data/processed/` contiene los datasets preparados; `notebooks/`, análisis; y `models/`, el baseline y sus métricas. Los archivos `.gitkeep` conservan las carpetas vacías en Git.

Los módulos de `src/` incluyen extracción controlada, limpieza, variables históricas, modelado y gráficos. El MVP utiliza exclusivamente los CSV locales y no consulta API-Football al navegar.

## Ejecución local

Crea un entorno virtual con Python 3.12:

```bash
python -m venv .venv
```

Actívalo en Windows PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
```

En macOS/Linux:

```bash
source .venv/bin/activate
```

Instala las dependencias e inicia Dash:

```bash
python -m pip install -r requirements.txt
python app.py
```

Abre http://127.0.0.1:8050 para ver la página inicial en modo de desarrollo.

## Despliegue en Render

El proyecto se desplegará como servicio web en Render. `render.yaml` define Python 3.12.0, el plan gratuito, la instalación de dependencias y el arranque con Gunicorn. Conecta el repositorio a Render y crea un Blueprint usando esa configuración.

El `Procfile` contiene el mismo comando de arranque:

```text
web: gunicorn --timeout 600 app:server
```

Gunicorn utiliza `server`, la aplicación WSGI expuesta por Dash en `app.py`.
