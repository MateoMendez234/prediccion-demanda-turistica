import os
import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st
from pathlib import Path

st.set_page_config(
    page_title="Dashboard Predicción Turística",
    page_icon="📊",
    layout="wide"
)

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
GLOBAL_PATH = DATA_DIR / "comparacion_modelos_h6.csv"
PRED_PATH = DATA_DIR / "predicciones_todos_modelos_h6.csv"
DEPTO_PATH = DATA_DIR / "metricas_departamento_todos_modelos_h6.csv"


@st.cache_data
def cargar_datos():
    for path in (GLOBAL_PATH, PRED_PATH, DEPTO_PATH):
        if not path.exists():
            raise FileNotFoundError(f"No se encontró el archivo de datos: {path}")

    comparacion = pd.read_csv(GLOBAL_PATH)
    predicciones = pd.read_csv(PRED_PATH)
    metricas_depto = pd.read_csv(DEPTO_PATH)

    if "Modelo" not in comparacion.columns and "modelo" in comparacion.columns:
        comparacion = comparacion.rename(columns={"modelo": "Modelo"})

    if "modelo" not in predicciones.columns and "Modelo" in predicciones.columns:
        predicciones = predicciones.rename(columns={"Modelo": "modelo"})

    if "departamento" not in predicciones.columns and "Departamento" in predicciones.columns:
        predicciones = predicciones.rename(columns={"Departamento": "departamento"})

    if "Modelo" not in metricas_depto.columns and "modelo" in metricas_depto.columns:
        metricas_depto = metricas_depto.rename(columns={"modelo": "Modelo"})

    if "departamento" not in metricas_depto.columns and "Departamento" in metricas_depto.columns:
        metricas_depto = metricas_depto.rename(columns={"Departamento": "departamento"})

    required_pred_cols = {"fecha", "real", "prediccion", "modelo", "departamento"}
    faltantes = required_pred_cols - set(predicciones.columns)
    if faltantes:
        raise ValueError(f"Faltan columnas en predicciones: {faltantes}")

    if "wMAPE" not in metricas_depto.columns:
        raise ValueError("Falta la columna 'wMAPE' en metricas_departamento_todos_modelos_h6.csv")

    predicciones["fecha"] = pd.to_datetime(predicciones["fecha"], errors="coerce")

    if "error_abs" not in predicciones.columns:
        predicciones["error_abs"] = (predicciones["real"] - predicciones["prediccion"]).abs()

    if "error_pct" not in predicciones.columns:
        predicciones["error_pct"] = predicciones["error_abs"] / predicciones["real"].replace(0, np.nan)

    return comparacion, predicciones, metricas_depto


def formatear_porcentaje(valor):
    try:
        return f"{float(valor):.2%}"
    except Exception:
        return "N/A"


def clasificar_wmape(wmape):
    if pd.isna(wmape):
        return "Sin dato"
    if wmape <= 0.15:
        return "Bueno"
    if wmape <= 0.30:
        return "Aceptable"
    return "Crítico"


comparacion, predicciones, metricas_depto = cargar_datos()

# Normalizar nombres clave por seguridad
if "modelo" in predicciones.columns and "Modelo" not in predicciones.columns:
    pass
elif "Modelo" in predicciones.columns and "modelo" not in predicciones.columns:
    predicciones = predicciones.rename(columns={"Modelo": "modelo"})

if "Modelo" not in comparacion.columns:
    st.error("El archivo comparacion_modelos_h6.csv debe tener la columna 'Modelo'.")
    st.stop()

metricas_depto["clasificacion"] = metricas_depto["wMAPE"].apply(clasificar_wmape)

st.title("Dashboard de Predicción Turística Departamental")
st.markdown(
    """
Este dashboard compara el desempeño de modelos de predicción turística con horizonte de 6 meses.
Permite revisar métricas globales, resultados por departamento, valores reales frente a predicciones y errores del modelo.
"""
)

st.sidebar.title("Filtros generales")
# Obtener modelos únicos y ordenarlos en el orden deseado
modelos_unicos = set(predicciones["modelo"].dropna().unique())
orden_preferido = ["SARIMA", "XGBoost", "Prophet"]
modelos_disponibles = [m for m in orden_preferido if m in modelos_unicos]
# Agregar cualquier otro modelo que no esté en el orden preferido
modelos_disponibles.extend([m for m in sorted(modelos_unicos) if m not in modelos_disponibles])

modelo_global = st.sidebar.selectbox("Modelo principal para análisis", modelos_disponibles)

departamentos_disponibles = sorted(predicciones["departamento"].dropna().unique())
departamento_global = st.sidebar.selectbox("Departamento", departamentos_disponibles)

st.divider()

comparacion_ordenada = comparacion.sort_values("wMAPE")
mejor_modelo = comparacion_ordenada.iloc[0]

col1, col2, col3, col4 = st.columns(4)
col1.metric("Mejor modelo", str(mejor_modelo["Modelo"]))
col2.metric("MAE", f"{mejor_modelo['MAE']:,.2f}")
col3.metric("RMSE", f"{mejor_modelo['RMSE']:,.2f}")
col4.metric("wMAPE", formatear_porcentaje(mejor_modelo["wMAPE"]))

st.divider()

tab1, tab2, tab3, tab4, tab5 = st.tabs([
    "Comparación de modelos",
    "Real vs predicho",
    "Análisis por departamento",
    "Errores",
    "Conclusiones"
])

with tab1:
    st.subheader("Comparación global de modelos")

    tabla_comp = comparacion.copy()
    tabla_comp["MAPE_%"] = tabla_comp["MAPE"].apply(formatear_porcentaje)
    tabla_comp["wMAPE_%"] = tabla_comp["wMAPE"].apply(formatear_porcentaje)

    st.dataframe(
        tabla_comp.sort_values("wMAPE"),
        use_container_width=True,
        hide_index=True
    )

    fig_wmape = px.bar(
        comparacion.sort_values("wMAPE"),
        x="Modelo",
        y="wMAPE",
        text=comparacion.sort_values("wMAPE")["wMAPE"].map(lambda x: f"{x:.2%}"),
        title="Comparación de modelos según wMAPE"
    )
    fig_wmape.update_traces(textposition="outside")
    fig_wmape.update_layout(yaxis_tickformat=".0%")
    st.plotly_chart(fig_wmape, use_container_width=True)

    col_a, col_b = st.columns(2)
    with col_a:
        fig_mae = px.bar(
            comparacion.sort_values("MAE"),
            x="Modelo",
            y="MAE",
            title="Comparación por MAE"
        )
        st.plotly_chart(fig_mae, use_container_width=True)

    with col_b:
        fig_rmse = px.bar(
            comparacion.sort_values("RMSE"),
            x="Modelo",
            y="RMSE",
            title="Comparación por RMSE"
        )
        st.plotly_chart(fig_rmse, use_container_width=True)

    st.info(
        "Se recomienda priorizar wMAPE porque pondera el error según el volumen real observado. "
        "Esto es útil cuando los departamentos tienen niveles de demanda turística muy diferentes."
    )

with tab2:
    st.subheader("Valores reales vs predichos")

    col_a, col_b = st.columns(2)
    with col_a:
        departamento_sel = st.selectbox(
            "Seleccione departamento para la serie",
            departamentos_disponibles,
            index=departamentos_disponibles.index(departamento_global),
            key="depto_real_pred"
        )
    with col_b:
        modelos_sel = st.multiselect(
            "Seleccione modelos para comparar",
            modelos_disponibles,
            default=modelos_disponibles,
            key="modelos_real_pred"
        )

    df_filtrado = predicciones[
        (predicciones["departamento"] == departamento_sel) &
        (predicciones["modelo"].isin(modelos_sel))
    ].copy()

    if df_filtrado.empty:
        st.warning("No hay datos para la selección actual.")
    else:
        real = df_filtrado[["fecha", "real"]].drop_duplicates()
        real["serie"] = "Real"
        real = real.rename(columns={"real": "valor"})

        pred = df_filtrado[["fecha", "modelo", "prediccion"]].copy()
        pred = pred.rename(columns={"modelo": "serie", "prediccion": "valor"})

        df_grafico = pd.concat([
            real[["fecha", "serie", "valor"]],
            pred[["fecha", "serie", "valor"]]
        ], ignore_index=True)

        fig = px.line(
            df_grafico,
            x="fecha",
            y="valor",
            color="serie",
            markers=True,
            title=f"Real vs predicho - {departamento_sel}"
        )
        st.plotly_chart(fig, use_container_width=True)

        st.dataframe(
            df_filtrado.sort_values(["fecha", "modelo"]),
            use_container_width=True,
            hide_index=True
        )

with tab3:
    st.subheader("Desempeño por departamento")

    # Ordenar modelos departamento con el mismo orden preferido
    modelos_depto_unicos = set(metricas_depto["Modelo"].dropna().unique())
    orden_preferido_depto = ["SARIMA", "XGBoost", "Prophet"]
    modelos_depto = [m for m in orden_preferido_depto if m in modelos_depto_unicos]
    modelos_depto.extend([m for m in sorted(modelos_depto_unicos) if m not in modelos_depto])
    
    modelo_depto_sel = st.selectbox(
        "Modelo para analizar por departamento",
        modelos_depto,
        index=modelos_depto.index(modelo_global) if modelo_global in modelos_depto else 0,
        key="modelo_depto"
    )

    df_depto = metricas_depto[metricas_depto["Modelo"] == modelo_depto_sel].copy()

    col1, col2 = st.columns(2)
    with col1:
        st.markdown("#### Mejores departamentos")
        st.dataframe(
            df_depto.sort_values("wMAPE").head(10),
            use_container_width=True,
            hide_index=True
        )

    with col2:
        st.markdown("#### Departamentos con mayor error")
        st.dataframe(
            df_depto.sort_values("wMAPE", ascending=False).head(10),
            use_container_width=True,
            hide_index=True
        )

    fig = px.bar(
        df_depto.sort_values("wMAPE"),
        x="departamento",
        y="wMAPE",
        color="clasificacion",
        title=f"wMAPE por departamento - {modelo_depto_sel}"
    )
    fig.update_layout(yaxis_tickformat=".0%", xaxis_tickangle=-45)
    st.plotly_chart(fig, use_container_width=True)

    st.markdown("#### Tabla completa")
    st.dataframe(
        df_depto.sort_values("wMAPE"),
        use_container_width=True,
        hide_index=True
    )

with tab4:
    st.subheader("Análisis de errores")

    modelo_error_sel = st.selectbox(
        "Modelo para análisis de error",
        modelos_disponibles,
        index=modelos_disponibles.index(modelo_global),
        key="modelo_error"
    )

    df_error = predicciones[predicciones["modelo"] == modelo_error_sel].copy()

    col1, col2, col3 = st.columns(3)
    col1.metric("Error absoluto promedio", f"{df_error['error_abs'].mean():,.2f}")
    col2.metric("Error absoluto máximo", f"{df_error['error_abs'].max():,.2f}")
    col3.metric("Error porcentual promedio", formatear_porcentaje(df_error["error_pct"].mean()))

    fig = px.scatter(
        df_error,
        x="real",
        y="prediccion",
        color="departamento",
        hover_data=["fecha", "departamento"],
        title=f"Dispersión real vs predicho - {modelo_error_sel}"
    )

    min_val = min(df_error["real"].min(), df_error["prediccion"].min())
    max_val = max(df_error["real"].max(), df_error["prediccion"].max())

    fig.add_shape(
        type="line",
        x0=min_val,
        y0=min_val,
        x1=max_val,
        y1=max_val,
        line=dict(dash="dash")
    )
    st.plotly_chart(fig, use_container_width=True)

    fig_box = px.box(
        df_error,
        x="departamento",
        y="error_abs",
        title=f"Distribución del error absoluto por departamento - {modelo_error_sel}"
    )
    fig_box.update_layout(xaxis_tickangle=-45)
    st.plotly_chart(fig_box, use_container_width=True)

with tab5:
    st.subheader("Conclusiones del análisis")

    mejor = comparacion.sort_values("wMAPE").iloc[0]
    peor = comparacion.sort_values("wMAPE", ascending=False).iloc[0]

    st.success(
        f"El mejor modelo global fue {mejor['Modelo']}, con un wMAPE de {mejor['wMAPE']:.2%}."
    )

    st.warning(
        f"El modelo con mayor error ponderado fue {peor['Modelo']}, con un wMAPE de {peor['wMAPE']:.2%}."
    )

    st.info(
        "El wMAPE se usa como métrica principal porque pondera el error según el volumen real. "
        "Esto evita que departamentos con valores muy bajos distorsionen excesivamente la evaluación global."
    )

    depto_modelo = metricas_depto[metricas_depto["Modelo"] == mejor["Modelo"]].copy()
    if not depto_modelo.empty:
        mejor_depto = depto_modelo.sort_values("wMAPE").iloc[0]
        peor_depto = depto_modelo.sort_values("wMAPE", ascending=False).iloc[0]
        st.markdown(
            f"""
**Lectura departamental del mejor modelo:**

- Mejor desempeño departamental: **{mejor_depto['departamento']}** con wMAPE de **{mejor_depto['wMAPE']:.2%}**.
- Departamento más difícil de predecir: **{peor_depto['departamento']}** con wMAPE de **{peor_depto['wMAPE']:.2%}**.
- Los departamentos con menor volumen o mayor volatilidad suelen presentar errores porcentuales más altos.
"""
        )

    st.markdown(
        """
**Recomendación para sustentación:**

El proyecto no debe presentarse solo como un modelo predictivo. Debe presentarse como un sistema de análisis que compara modelos, selecciona el mejor con métricas objetivas y permite explorar el desempeño por departamento.
"""
    )
