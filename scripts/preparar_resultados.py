"""
Une resultados de varios modelos para el dashboard de Streamlit.

Uso:
    python scripts/preparar_resultados.py

Este script busca en data/ archivos con estos patrones:
    resultados_globales_*_h6.csv
    predicciones_*_h6_detalle.csv
    resultados_*_h6_por_departamento.csv

Y crea:
    data/comparacion_modelos_h6.csv
    data/predicciones_todos_modelos_h6.csv
    data/metricas_departamento_todos_modelos_h6.csv
"""

from pathlib import Path
import re
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"


def nombre_modelo_desde_archivo(path: Path) -> str:
    nombre = path.stem
    nombre = nombre.replace("resultados_globales_", "")
    nombre = nombre.replace("predicciones_", "")
    nombre = nombre.replace("resultados_", "")
    nombre = nombre.replace("_por_departamento", "")
    nombre = nombre.replace("_detalle", "")
    if not nombre.endswith("_h6"):
        nombre = f"{nombre}_h6"
    return nombre


def preparar_globales():
    archivos = sorted(DATA_DIR.glob("resultados_globales_*_h6.csv"))
    if not archivos:
        raise FileNotFoundError("No se encontraron archivos resultados_globales_*_h6.csv en data/.")

    dfs = []
    for archivo in archivos:
        df = pd.read_csv(archivo)
        if "Modelo" not in df.columns:
            df["Modelo"] = nombre_modelo_desde_archivo(archivo)
        dfs.append(df[["Modelo", "MAE", "RMSE", "MAPE", "wMAPE"]])

    salida = pd.concat(dfs, ignore_index=True)
    salida.to_csv(DATA_DIR / "comparacion_modelos_h6.csv", index=False)
    print(f"OK: comparacion_modelos_h6.csv ({salida.shape[0]} filas)")


def detectar_columna_prediccion(df: pd.DataFrame):
    candidatas = [c for c in df.columns if c.lower().startswith("pred")]
    if "prediccion" in df.columns:
        return "prediccion"
    if len(candidatas) == 1:
        return candidatas[0]
    if len(candidatas) > 1:
        # Evitar elegir columnas auxiliares si existen varias.
        for c in candidatas:
            if c.lower() not in {"pred", "prediction"}:
                return c
    raise ValueError("No se pudo detectar la columna de predicción. Debe llamarse prediccion o empezar por pred.")


def preparar_predicciones():
    archivos = sorted(DATA_DIR.glob("predicciones_*_h6_detalle.csv"))
    if not archivos:
        raise FileNotFoundError("No se encontraron archivos predicciones_*_h6_detalle.csv en data/.")

    dfs = []
    for archivo in archivos:
        df = pd.read_csv(archivo)
        modelo = nombre_modelo_desde_archivo(archivo)
        col_pred = detectar_columna_prediccion(df)
        df = df.rename(columns={col_pred: "prediccion"})
        df["modelo"] = modelo

        columnas_necesarias = ["fecha", "departamento", "real", "prediccion", "modelo"]
        if "departamento_id" in df.columns:
            columnas_necesarias.insert(2, "departamento_id")

        faltantes = [c for c in columnas_necesarias if c not in df.columns]
        if faltantes:
            raise ValueError(f"{archivo.name} no tiene las columnas necesarias: {faltantes}")

        df = df[columnas_necesarias].copy()
        df["fecha"] = pd.to_datetime(df["fecha"], errors="coerce")
        df["error_abs"] = (df["real"] - df["prediccion"]).abs()
        df["error_pct"] = df["error_abs"] / df["real"].replace(0, np.nan)
        dfs.append(df)

    salida = pd.concat(dfs, ignore_index=True)
    salida.to_csv(DATA_DIR / "predicciones_todos_modelos_h6.csv", index=False)
    print(f"OK: predicciones_todos_modelos_h6.csv ({salida.shape[0]} filas)")


def preparar_metricas_departamento():
    archivos = sorted(DATA_DIR.glob("resultados_*_h6_por_departamento.csv"))
    archivos = [a for a in archivos if not a.name.startswith("resultados_globales_")]
    if not archivos:
        raise FileNotFoundError("No se encontraron archivos resultados_*_h6_por_departamento.csv en data/.")

    dfs = []
    for archivo in archivos:
        df = pd.read_csv(archivo)
        df["Modelo"] = nombre_modelo_desde_archivo(archivo)

        columnas = ["departamento", "departamento_id", "Modelo", "MAE", "RMSE", "MAPE", "wMAPE"]
        columnas = [c for c in columnas if c in df.columns]
        faltantes = [c for c in ["departamento", "Modelo", "MAE", "RMSE", "MAPE", "wMAPE"] if c not in columnas]
        if faltantes:
            raise ValueError(f"{archivo.name} no tiene columnas necesarias: {faltantes}")
        dfs.append(df[columnas])

    salida = pd.concat(dfs, ignore_index=True)
    salida.to_csv(DATA_DIR / "metricas_departamento_todos_modelos_h6.csv", index=False)
    print(f"OK: metricas_departamento_todos_modelos_h6.csv ({salida.shape[0]} filas)")


if __name__ == "__main__":
    preparar_globales()
    preparar_predicciones()
    preparar_metricas_departamento()
