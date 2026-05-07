# ==========================================
# XGBOOST - HORIZONTE 6 MES
# Dataset: 12_dataset_modelado_h1_limpio.csv
# ==========================================

import pandas as pd
import numpy as np
import warnings
import matplotlib.pyplot as plt

from xgboost import XGBRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error

warnings.filterwarnings("ignore")

# ==========================================
# 1. CARGA DE DATOS
# ==========================================
ruta_archivo = "/content/h6.csv"

df = pd.read_csv(ruta_archivo)

print("Shape total:", df.shape)
print("Columnas:", df.columns.tolist()[:15], "...")
print("Nulos totales:", df.isna().sum().sum())

# ==========================================
# 2. VALIDAR TARGET
# ==========================================
if "target" not in df.columns:
    raise ValueError("No se encontró la columna 'target' en el archivo.")

# ==========================================
# 3. SI EXISTE FECHA, HACER PARTICIÓN TEMPORAL
# ==========================================
# OJO:
# Si en tu limpieza eliminaste la fecha, este bloque no sirve.
# En ese caso, habría que rehacer el archivo limpio conservando 'fecha'.
# Aquí asumimos que la fecha sí está presente.
if "fecha" not in df.columns:
    raise ValueError(
        "El archivo limpio no tiene la columna 'fecha'. "
        "Para hacer series temporales correctamente, debes conservar 'fecha' en el dataset limpio."
    )

df["fecha"] = pd.to_datetime(df["fecha"], errors="coerce")

fecha_fin_train = pd.Timestamp("2024-12-01")

df_train = df[df["fecha"] <= fecha_fin_train].copy()
df_test = df[df["fecha"] > fecha_fin_train].copy()

print("\nTrain:", df_train.shape)
print("Test:", df_test.shape)

# ==========================================
# 4. DEFINICIÓN DE FEATURES Y TARGET
# ==========================================
columnas_excluir = ["fecha", "target"]
if "departamento" in df.columns:
    columnas_excluir.append("departamento")

features = [col for col in df.columns if col not in columnas_excluir]

X_train = df_train[features].copy()
y_train = df_train["target"].copy()

X_test = df_test[features].copy()
y_test = df_test["target"].copy()

print("\nNúmero de features:", len(features))
print("Primeras 20 features:", features[:20])

# ==========================================
# 5. FUNCIÓN DE MÉTRICAS
# ==========================================
def calcular_metricas(y_true, y_pred, modelo_nombre="XGBoost"):
    y_true = np.array(y_true, dtype=float)
    y_pred = np.array(y_pred, dtype=float)

    mae = mean_absolute_error(y_true, y_pred)
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))

    mask = y_true != 0
    mape = np.mean(np.abs((y_true[mask] - y_pred[mask]) / y_true[mask])) if mask.sum() > 0 else np.nan

    denom = np.sum(np.abs(y_true))
    wmape = np.sum(np.abs(y_true - y_pred)) / denom if denom != 0 else np.nan

    return pd.DataFrame({
        "Modelo": [modelo_nombre],
        "MAE": [mae],
        "RMSE": [rmse],
        "MAPE": [mape],
        "wMAPE": [wmape]
    })

# ==========================================
# 6. ENTRENAMIENTO DEL MODELO
# ==========================================
modelo_xgb = XGBRegressor(
    n_estimators=300,
    learning_rate=0.05,
    max_depth=6,
    min_child_weight=3,
    subsample=0.8,
    colsample_bytree=0.8,
    reg_alpha=0.0,
    reg_lambda=1.0,
    random_state=42,
    objective="reg:squarederror"
)

modelo_xgb.fit(X_train, y_train)

# ==========================================
# 7. PREDICCIÓN
# ==========================================
y_pred = modelo_xgb.predict(X_test)

# Evitar predicciones negativas
y_pred = np.maximum(y_pred, 0)

# ==========================================
# 8. RESULTADOS GLOBALES
# ==========================================
resultados_xgb = calcular_metricas(y_test, y_pred, "XGBoost_h6")

print("\nResultados globales XGBoost:")
print(resultados_xgb)

# ==========================================
# 9. RESULTADOS POR DEPARTAMENTO
# ==========================================
columnas_resultado = ["fecha"]

if "departamento" in df_test.columns:
    columnas_resultado.append("departamento")

if "departamento_id" in df_test.columns:
    columnas_resultado.append("departamento_id")

df_resultados = df_test[columnas_resultado].copy()
df_resultados["real"] = y_test.values
df_resultados["pred_xgboost"] = y_pred

# Si hay nombre del departamento, usarlo para agrupar
if "departamento" in df_resultados.columns:
    metricas_por_departamento = []

    for depto, grupo in df_resultados.groupby("departamento"):
        y_true_depto = grupo["real"].values
        y_pred_depto = grupo["pred_xgboost"].values

        mae = mean_absolute_error(y_true_depto, y_pred_depto)
        rmse = np.sqrt(mean_squared_error(y_true_depto, y_pred_depto))

        mask = y_true_depto != 0
        mape = np.mean(
            np.abs((y_true_depto[mask] - y_pred_depto[mask]) / y_true_depto[mask])
        ) if mask.sum() > 0 else np.nan

        denom = np.sum(np.abs(y_true_depto))
        wmape = np.sum(np.abs(y_true_depto - y_pred_depto)) / denom if denom != 0 else np.nan

        fila = {
            "departamento": depto,
            "MAE": mae,
            "RMSE": rmse,
            "MAPE": mape,
            "wMAPE": wmape
        }

        # agregar también el id si existe
        if "departamento_id" in grupo.columns:
            fila["departamento_id"] = grupo["departamento_id"].iloc[0]

        metricas_por_departamento.append(fila)

    df_metricas_depto = pd.DataFrame(metricas_por_departamento).sort_values("wMAPE")

    # reordenar columnas para que se vea mejor
    columnas_ordenadas = ["departamento"]
    if "departamento_id" in df_metricas_depto.columns:
        columnas_ordenadas.append("departamento_id")
    columnas_ordenadas += ["MAE", "RMSE", "MAPE", "wMAPE"]

    df_metricas_depto = df_metricas_depto[columnas_ordenadas]

    print("\nTop 10 departamentos con mejor desempeño XGBoost:")
    print(df_metricas_depto.head(10))

else:
    print("\nNo se encontró la columna 'departamento'.")
    df_metricas_depto = pd.DataFrame()
# ==========================================
# 10. IMPORTANCIA DE VARIABLES
# ==========================================
importancias = pd.Series(modelo_xgb.feature_importances_, index=features).sort_values(ascending=False)

plt.figure(figsize=(10, 6))
importancias.head(15).sort_values().plot(kind="barh")
plt.title("Top 15 variables más importantes - XGBoost")
plt.xlabel("Importancia")
plt.tight_layout()
plt.show()

# ==========================================
# 11. GUARDAR RESULTADOS
# ==========================================
resultados_xgb.to_csv("resultados_globales_xgboost_h6.csv", index=False)
df_resultados.to_csv("predicciones_xgboost_h6_detalle.csv", index=False)

if not df_metricas_depto.empty:
    df_metricas_depto.to_csv("resultados_xgboost_h6_por_departamento.csv", index=False)

print("\nArchivos guardados:")
print("- resultados_globales_xgboost_h6.csv")
print("- predicciones_xgboost_h6_detalle.csv")
if not df_metricas_depto.empty:
    print("- resultados_xgboost_h6_por_departamento.csv")