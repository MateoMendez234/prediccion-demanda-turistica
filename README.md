# Dashboard de Predicción Turística Departamental

Este proyecto contiene una aplicación en Streamlit para comparar modelos de predicción turística con horizonte de 6 meses.

## Objetivo

Visualizar y comparar el desempeño de modelos predictivos para demanda turística departamental, usando métricas globales, análisis por departamento, valores reales vs predichos y análisis de errores.

## Archivos principales

```text
app.py
requirements.txt
README.md
data/
  comparacion_modelos_h6.csv
  predicciones_todos_modelos_h6.csv
  metricas_departamento_todos_modelos_h6.csv
  resultados_globales_xgboost_h6.csv
  predicciones_xgboost_h6_detalle.csv
  resultados_xgboost_h6_por_departamento.csv
scripts/
  preparar_resultados.py
```

## Métricas usadas

- MAE
- RMSE
- MAPE
- wMAPE

La métrica principal recomendada es **wMAPE**, porque pondera el error según el volumen real observado y es más estable cuando existen departamentos con tamaños de demanda muy diferentes.

## Cómo ejecutar localmente

```bash
pip install -r requirements.txt
streamlit run app.py
```

## Cómo agregar los otros 2 modelos

Agrega los CSV de cada modelo en la carpeta `data/` usando este patrón de nombres:

```text
resultados_globales_NOMBREMODELO_h6.csv
predicciones_NOMBREMODELO_h6_detalle.csv
resultados_NOMBREMODELO_h6_por_departamento.csv
```

Los archivos globales deben tener columnas:

```text
Modelo, MAE, RMSE, MAPE, wMAPE
```

Los archivos de predicciones deben tener columnas como estas:

```text
fecha, departamento, departamento_id, real, pred_NOMBREMODELO
```

Luego ejecuta:

```bash
python scripts/preparar_resultados.py
```

Ese script volverá a crear:

```text
comparacion_modelos_h6.csv
predicciones_todos_modelos_h6.csv
metricas_departamento_todos_modelos_h6.csv
```

Después abre de nuevo Streamlit.

## Deploy en Streamlit Community Cloud

1. Sube esta carpeta a GitHub.
2. En Streamlit Community Cloud, conecta el repositorio.
3. Selecciona `app.py` como archivo principal.
4. Haz deploy.

## Resultado actual incluido

La carpeta ya viene cargada con los resultados de XGBoost h6. Cuando agregues los otros dos modelos, el dashboard los detectará al preparar nuevamente los archivos combinados.
