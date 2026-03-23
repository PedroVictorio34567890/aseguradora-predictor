"""
App principal — Predictor de Ventas con Reentrenamiento Automático
Ejecutar: streamlit run app.py
"""

import streamlit as st
import pandas as pd
import numpy as np
from pathlib import Path
import sys, time

sys.path.insert(0, str(Path(__file__).parent))

from utils.data_pipeline import (
    validate_uploaded_csv, load_and_merge_csvs, prepare_train_data,
    prepare_prediction_row, save_historic, load_historic,
    append_real_sale, load_predictions, save_prediction_record,
    load_config, save_config,
)
from models.ml_model import (
    train_model, predict_next_month, model_exists,
    load_metadata, get_model_summary,
)
from utils.charts import (
    fig_historico_con_prediccion, fig_error_evolucion,
    fig_feature_importance, fig_prediccion_vs_real, fig_gauge_accuracy,
)

# ── Configuración de página ──────────────────────────────────────────────────
st.set_page_config(
    page_title="Predictor de Ventas",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── CSS personalizado ────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');

html, body, [class*="css"] { font-family: 'Inter', sans-serif; }

.metric-card {
    background: linear-gradient(135deg, #1e293b 0%, #0f172a 100%);
    border: 1px solid rgba(79,110,247,0.25);
    border-radius: 12px;
    padding: 1.2rem 1.4rem;
    margin-bottom: 0.5rem;
}
.metric-label {
    font-size: 0.72rem;
    font-weight: 600;
    letter-spacing: 0.08em;
    text-transform: uppercase;
    color: #64748b;
    margin-bottom: 0.3rem;
}
.metric-value {
    font-size: 1.65rem;
    font-weight: 700;
    color: #f1f5f9;
    line-height: 1.2;
}
.metric-sub {
    font-size: 0.78rem;
    color: #94a3b8;
    margin-top: 0.2rem;
}
.prediction-hero {
    background: linear-gradient(135deg, #1e3a5f 0%, #0c1a2e 100%);
    border: 1px solid rgba(79,110,247,0.4);
    border-radius: 16px;
    padding: 2rem 2.5rem;
    text-align: center;
    margin: 1rem 0;
}
.prediction-hero .amount {
    font-size: 3rem;
    font-weight: 800;
    color: #4F6EF7;
    letter-spacing: -0.03em;
}
.prediction-hero .month {
    font-size: 1.1rem;
    color: #94a3b8;
    margin-bottom: 0.5rem;
}
.prediction-hero .ci {
    font-size: 0.9rem;
    color: #64748b;
    margin-top: 0.5rem;
}
.status-pill {
    display: inline-block;
    padding: 0.2rem 0.8rem;
    border-radius: 99px;
    font-size: 0.75rem;
    font-weight: 600;
}
.status-ok    { background: rgba(16,185,129,0.15); color: #10b981; }
.status-warn  { background: rgba(245,158,11,0.15); color: #f59e0b; }
.status-none  { background: rgba(148,163,184,0.15); color: #94a3b8; }
.section-title {
    font-size: 1.15rem;
    font-weight: 600;
    color: #e2e8f0;
    border-left: 3px solid #4F6EF7;
    padding-left: 0.75rem;
    margin: 1.5rem 0 1rem;
}
.sidebar-stat {
    display: flex;
    justify-content: space-between;
    padding: 0.4rem 0;
    border-bottom: 1px solid rgba(148,163,184,0.1);
    font-size: 0.82rem;
}
.sidebar-stat .label { color: #64748b; }
.sidebar-stat .value { color: #e2e8f0; font-weight: 500; }
</style>
""", unsafe_allow_html=True)

# ── Estado de sesión ─────────────────────────────────────────────────────────
if "historic_df" not in st.session_state:
    st.session_state.historic_df = load_historic()
if "trained"     not in st.session_state:
    st.session_state.trained = model_exists()
if "prediction"  not in st.session_state:
    st.session_state.prediction = None
if "pred_ci"     not in st.session_state:
    st.session_state.pred_ci = None
if "pred_date"   not in st.session_state:
    st.session_state.pred_date = None
if "features"    not in st.session_state:
    st.session_state.features = None

# ── Sidebar ──────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("## 📈 Predictor de Ventas")
    st.markdown("---")

    summary = get_model_summary()
    estado  = summary.get("estado", "Sin entrenar")
    pill    = "status-ok" if estado == "Entrenado" else "status-none"
    st.markdown(
        f'<span class="status-pill {pill}">{estado}</span>',
        unsafe_allow_html=True,
    )

    if estado == "Entrenado":
        st.markdown("")
        for key, label in [
            ("mae",  "Error medio (MAE)"),
            ("mape", "Error relativo"),
            ("r2",   "R²"),
            ("n_reentrenamientos", "Reentrenamientos"),
            ("ultimo_dato", "Último dato"),
        ]:
            val = summary.get(key, "—")
            st.markdown(
                f'<div class="sidebar-stat"><span class="label">{label}</span>'
                f'<span class="value">{val}</span></div>',
                unsafe_allow_html=True,
            )

    st.markdown("---")
    page = st.radio(
        "Navegar a:",
        ["🏠 Inicio",
         "📂 Cargar datos",
         "🧠 Entrenar modelo",
         "🔮 Predicción",
         "✅ Registrar venta real",
         "📊 Análisis de errores"],
        label_visibility="collapsed",
    )

# ── Helpers ──────────────────────────────────────────────────────────────────
def metric_card(label: str, value: str, sub: str = ""):
    st.markdown(
        f'<div class="metric-card">'
        f'<div class="metric-label">{label}</div>'
        f'<div class="metric-value">{value}</div>'
        f'{"<div class=metric-sub>" + sub + "</div>" if sub else ""}'
        f'</div>',
        unsafe_allow_html=True,
    )

def section(title: str):
    st.markdown(f'<div class="section-title">{title}</div>', unsafe_allow_html=True)

# ════════════════════════════════════════════════════════════════════════════
# PÁGINA 1 — INICIO
# ════════════════════════════════════════════════════════════════════════════
if page == "🏠 Inicio":
    st.title("Predictor de Ventas Hospitalarias")
    st.markdown("Sistema de predicción mensual con reentrenamiento continuo.")

    df = st.session_state.historic_df
    pred_df = load_predictions()
    meta = load_metadata()

    col1, col2, col3, col4 = st.columns(4)
    with col1:
        meses = len(df) if df is not None else 0
        metric_card("Meses de histórico", str(meses), "registros cargados")
    with col2:
        metric_card("Estado del modelo",
                    "✓ Listo" if st.session_state.trained else "✗ Sin entrenar",
                    summary.get("entrenado_el", "")[:10] if st.session_state.trained else "ve a Entrenar")
    with col3:
        if pred_df is not None and not pred_df.dropna(subset=["real"]).empty:
            mean_err = pred_df.dropna(subset=["error_pct"])["error_pct"].mean()
            metric_card("Error medio", f"{mean_err:.1f}%", "últimas predicciones")
        else:
            metric_card("Error medio", "—", "sin predicciones confirmadas")
    with col4:
        if pred_df is not None:
            n_pred = pred_df.dropna(subset=["real"]).shape[0]
            metric_card("Ciclos completados", str(n_pred), "meses confirmados")
        else:
            metric_card("Ciclos completados", "0", "meses confirmados")

    if df is not None:
        section("Evolución de ventas")
        if st.session_state.prediction and st.session_state.pred_date:
            fig = fig_historico_con_prediccion(
                df, st.session_state.pred_date,
                st.session_state.prediction,
                st.session_state.pred_ci or 0,
            )
        else:
            import plotly.graph_objects as go
            fig = go.Figure()
            fig.add_trace(go.Scatter(
                x=df["fecha"], y=df["ventas"],
                fill="tozeroy",
                fillcolor="rgba(79,110,247,0.08)",
                line=dict(color="#4F6EF7", width=2.5),
                hovertemplate="%{x|%b %Y}: <b>%{y:,.0f} €</b><extra></extra>",
            ))
            fig.update_layout(
                plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)",
                margin=dict(l=10, r=10, t=10, b=10),
                yaxis=dict(gridcolor="rgba(148,163,184,0.15)", tickformat=",.0f", ticksuffix=" €"),
                xaxis=dict(showgrid=False),
                height=320,
            )
        st.plotly_chart(fig, use_container_width=True)

    st.markdown("---")
    st.markdown("""
    **Flujo de trabajo mensual:**  
    1. **Carga** tus datos históricos (CSV)  →  
    2. **Entrena** el modelo por primera vez  →  
    3. **Consulta** la predicción del mes siguiente  →  
    4. Cuando acabe el mes, **registra** la venta real  →  
    5. El modelo **se reentrena** automáticamente  →  Repite desde 3
    """)

# ════════════════════════════════════════════════════════════════════════════
# PÁGINA 2 — CARGAR DATOS
# ════════════════════════════════════════════════════════════════════════════
elif page == "📂 Cargar datos":
    st.title("📂 Cargar datos")
    st.markdown("Sube los ficheros CSV con tus datos históricos.")

    with st.expander("ℹ️ Formato esperado de los CSV", expanded=False):
        st.markdown("""
**ventas.csv** (obligatorio):
```
fecha,ventas
2022-01,320000
2022-02,295000
...
```

**hospitales.csv** (opcional):
```
fecha,hospital,n_visitas,zona
2022-01,H. Central,4200,Norte
...
```

**competidores.csv** (opcional):
```
fecha,precio_competidor,cuota_mercado
2022-01,125.5,0.32
...
```
*Fechas aceptadas: YYYY-MM, YYYY-MM-DD o DD/MM/YYYY*
        """)

    col1, col2, col3 = st.columns(3)

    with col1:
        section("Ventas (obligatorio)")
        ventas_file = st.file_uploader("ventas.csv", type=["csv"], key="ventas_upload")
        if ventas_file:
            try:
                ventas_df = pd.read_csv(ventas_file)
                ok, msg = validate_uploaded_csv(ventas_df)
                if ok:
                    st.success(f"✓ {len(ventas_df)} filas cargadas")
                    st.dataframe(ventas_df.head(4), use_container_width=True)
                else:
                    st.error(msg)
                    ventas_df = None
            except Exception as e:
                st.error(f"Error leyendo el archivo: {e}")
                ventas_df = None
        else:
            ventas_df = None

    with col2:
        section("Hospitales (opcional)")
        hosp_file = st.file_uploader("hospitales.csv", type=["csv"], key="hosp_upload")
        if hosp_file:
            try:
                hosp_df = pd.read_csv(hosp_file)
                st.success(f"✓ {len(hosp_df)} filas cargadas")
                st.dataframe(hosp_df.head(4), use_container_width=True)
            except Exception as e:
                st.error(str(e))
                hosp_df = None
        else:
            hosp_df = None

    with col3:
        section("Competidores (opcional)")
        comp_file = st.file_uploader("competidores.csv", type=["csv"], key="comp_upload")
        if comp_file:
            try:
                comp_df = pd.read_csv(comp_file)
                st.success(f"✓ {len(comp_df)} filas cargadas")
                st.dataframe(comp_df.head(4), use_container_width=True)
            except Exception as e:
                st.error(str(e))
                comp_df = None
        else:
            comp_df = None

    st.markdown("---")
    if ventas_df is not None:
        if st.button("💾 Guardar y preparar datos", type="primary", use_container_width=True):
            with st.spinner("Procesando y unificando datos..."):
                try:
                    merged = load_and_merge_csvs(ventas_df, hosp_df, comp_df)
                    save_historic(merged)
                    st.session_state.historic_df = merged
                    st.success(f"✅ Datos guardados correctamente. {len(merged)} meses disponibles.")
                    time.sleep(1)
                    st.rerun()
                except Exception as e:
                    st.error(f"Error al procesar: {e}")
    else:
        st.info("Sube al menos el archivo de ventas para continuar.")

# ════════════════════════════════════════════════════════════════════════════
# PÁGINA 3 — ENTRENAR MODELO
# ════════════════════════════════════════════════════════════════════════════
elif page == "🧠 Entrenar modelo":
    st.title("🧠 Entrenar modelo")

    df = st.session_state.historic_df
    if df is None:
        st.warning("Primero debes cargar los datos históricos.")
        st.stop()

    st.markdown(f"**{len(df)} meses** disponibles para entrenamiento.")

    col_a, col_b = st.columns([2, 1])
    with col_a:
        section("Configuración")
        n_splits = st.slider("Folds de validación cruzada temporal", 2, 5, 3,
                             help="Más folds = evaluación más robusta pero más lenta.")
        st.caption(
            "El modelo usa **XGBoost** con lags temporales, medias móviles, "
            "estacionalidad y festivos como features automáticas."
        )
    with col_b:
        if model_exists():
            section("Modelo actual")
            meta = load_metadata()
            if meta:
                m = meta["metrics"]
                st.metric("MAE",  f"{m.get('mae', 0):,.0f} €")
                st.metric("MAPE", f"{m.get('mape', 0):.1f} %")
                st.metric("R²",   f"{m.get('r2', 0):.3f}")

    st.markdown("---")
    if st.button("🚀 Entrenar / Reentrenar ahora", type="primary", use_container_width=True):
        with st.spinner("Entrenando modelo..."):
            try:
                X, y, dates, features = prepare_train_data(df)
                result = train_model(X, y, dates, features, n_splits=n_splits)
                st.session_state.trained   = True
                st.session_state.features  = features

                m = result["metrics"]
                st.success("✅ Modelo entrenado correctamente")

                c1, c2, c3, c4 = st.columns(4)
                with c1: metric_card("MAE",  f"{m['mae']:,.0f} €",   "error absoluto medio")
                with c2: metric_card("RMSE", f"{m['rmse']:,.0f} €",  "raíz error cuadrático")
                with c3: metric_card("R²",   f"{m['r2']:.3f}",       "varianza explicada")
                with c4: metric_card("MAPE", f"{m['mape']:.1f}%",    "error relativo medio")

                section("Importancia de variables")
                imp = result["metadata"]["feature_importance"]
                st.plotly_chart(fig_feature_importance(imp), use_container_width=True)

            except Exception as e:
                st.error(f"Error durante el entrenamiento: {e}")
                st.exception(e)

# ════════════════════════════════════════════════════════════════════════════
# PÁGINA 4 — PREDICCIÓN
# ════════════════════════════════════════════════════════════════════════════
elif page == "🔮 Predicción":
    st.title("🔮 Predicción del próximo mes")

    if not st.session_state.trained:
        st.warning("Primero entrena el modelo.")
        st.stop()

    df = st.session_state.historic_df
    if df is None:
        st.warning("No hay datos cargados.")
        st.stop()

    if st.button("🔮 Generar predicción", type="primary", use_container_width=False):
        with st.spinner("Calculando predicción..."):
            try:
                meta     = load_metadata()
                features = meta["feature_names"]
                X_pred, next_date = prepare_prediction_row(df, features)
                pred, ci  = predict_next_month(X_pred)

                st.session_state.prediction = pred
                st.session_state.pred_ci    = ci
                st.session_state.pred_date  = next_date

                save_prediction_record(next_date, pred)

            except Exception as e:
                st.error(f"Error: {e}")
                st.stop()

    if st.session_state.prediction is not None:
        pred      = st.session_state.prediction
        ci        = st.session_state.pred_ci or 0
        next_date = st.session_state.pred_date
        month_str = pd.Timestamp(next_date).strftime("%B %Y").capitalize()

        st.markdown(
            f'<div class="prediction-hero">'
            f'<div class="month">Predicción para {month_str}</div>'
            f'<div class="amount">{pred:,.0f} €</div>'
            f'<div class="ci">Intervalo de confianza 80%: '
            f'{max(0, pred - ci):,.0f} € — {pred + ci:,.0f} €</div>'
            f'</div>',
            unsafe_allow_html=True,
        )

        col1, col2 = st.columns([3, 1])
        with col1:
            section("Contexto histórico")
            fig = fig_historico_con_prediccion(df, next_date, pred, ci)
            st.plotly_chart(fig, use_container_width=True)
        with col2:
            meta = load_metadata()
            if meta:
                mape = meta["metrics"].get("mape", 15)
                section("Precisión del modelo")
                st.plotly_chart(fig_gauge_accuracy(mape), use_container_width=True)
                st.caption(f"Basada en {meta['metrics'].get('n_samples','?')} muestras de entrenamiento.")
    else:
        st.info("Pulsa el botón para generar la predicción del mes siguiente.")

# ════════════════════════════════════════════════════════════════════════════
# PÁGINA 5 — REGISTRAR VENTA REAL
# ════════════════════════════════════════════════════════════════════════════
elif page == "✅ Registrar venta real":
    st.title("✅ Registrar venta real y reentrenar")
    st.markdown(
        "Cuando termina el mes, introduce la venta real. "
        "El sistema calculará el error y **reentrenará el modelo** automáticamente."
    )

    pred_df = load_predictions()

    # Detectar predicciones pendientes de confirmar
    pendientes = []
    if pred_df is not None:
        pendientes = pred_df[pred_df["real"].isna()]["fecha"].tolist()

    col1, col2 = st.columns(2)
    with col1:
        section("Datos del mes a registrar")

        if pendientes:
            fechas_str = [pd.Timestamp(f).strftime("%B %Y") for f in pendientes]
            sel = st.selectbox("Mes con predicción pendiente", options=fechas_str)
            fecha_sel = pendientes[fechas_str.index(sel)]
            pred_val = pred_df[pred_df["fecha"] == fecha_sel]["prediccion"].values[0]
            st.info(f"Predicción registrada: **{pred_val:,.0f} €**")
        else:
            fecha_sel = st.date_input("Mes (cualquier día del mes)").replace(day=1)
            pred_val = st.number_input("Predicción que hiciste (€)", min_value=0.0, step=1000.0)

        venta_real = st.number_input(
            "Venta real obtenida (€)", min_value=0.0, step=1000.0,
            help="Introduce el total de ventas del mes cerrado."
        )

    with col2:
        if venta_real > 0 and pred_val > 0:
            section("Vista previa del error")
            error_abs = abs(venta_real - pred_val)
            error_pct = error_abs / venta_real * 100
            c = "#10b981" if error_pct <= 10 else "#f59e0b" if error_pct <= 20 else "#ef4444"

            st.markdown(
                f'<div class="metric-card">'
                f'<div class="metric-label">Error absoluto</div>'
                f'<div class="metric-value" style="color:{c}">{error_abs:,.0f} €</div>'
                f'</div>',
                unsafe_allow_html=True,
            )
            st.markdown(
                f'<div class="metric-card">'
                f'<div class="metric-label">Error relativo</div>'
                f'<div class="metric-value" style="color:{c}">{error_pct:.1f}%</div>'
                f'<div class="metric-sub">{"🟢 Excelente" if error_pct <= 10 else "🟡 Mejorable" if error_pct <= 20 else "🔴 Alto"}</div>'
                f'</div>',
                unsafe_allow_html=True,
            )

    st.markdown("---")
    if st.button("💾 Guardar y reentrenar modelo", type="primary", use_container_width=True):
        if venta_real <= 0:
            st.error("Introduce una venta real mayor que 0.")
        else:
            with st.spinner("Guardando datos y reentrenando el modelo..."):
                try:
                    # 1. Actualizar histórico + registro de predicciones
                    df_updated = append_real_sale(str(fecha_sel), venta_real, pred_val)
                    st.session_state.historic_df = df_updated

                    # 2. Reentrenar con todos los datos
                    X, y, dates, features = prepare_train_data(df_updated)
                    result = train_model(X, y, dates, features)
                    st.session_state.trained  = True
                    st.session_state.features = features

                    # Reset predicción previa
                    st.session_state.prediction = None
                    st.session_state.pred_ci    = None
                    st.session_state.pred_date  = None

                    m = result["metrics"]
                    st.success(
                        f"✅ Modelo reentrenado correctamente. "
                        f"Nuevo MAE: {m['mae']:,.0f} € | MAPE: {m['mape']:.1f}%"
                    )
                    st.balloons()

                except Exception as e:
                    st.error(f"Error durante el reentrenamiento: {e}")
                    st.exception(e)

# ════════════════════════════════════════════════════════════════════════════
# PÁGINA 6 — ANÁLISIS DE ERRORES
# ════════════════════════════════════════════════════════════════════════════
elif page == "📊 Análisis de errores":
    st.title("📊 Análisis del rendimiento")

    pred_df = load_predictions()
    df      = st.session_state.historic_df

    if pred_df is None or pred_df.dropna(subset=["real"]).empty:
        st.info(
            "Aún no hay predicciones confirmadas. "
            "Registra al menos una venta real para ver el análisis."
        )
        st.stop()

    confirmed = pred_df.dropna(subset=["real"])
    mean_err  = confirmed["error_pct"].mean()
    best_err  = confirmed["error_pct"].min()
    worst_err = confirmed["error_pct"].max()
    trend     = "mejorando" if len(confirmed) > 1 and confirmed["error_pct"].iloc[-1] < confirmed["error_pct"].iloc[0] else "estable"

    c1, c2, c3, c4 = st.columns(4)
    with c1: metric_card("Error medio", f"{mean_err:.1f}%", f"en {len(confirmed)} meses")
    with c2: metric_card("Mejor mes",   f"{best_err:.1f}%", "mínimo error")
    with c3: metric_card("Peor mes",    f"{worst_err:.1f}%", "máximo error")
    with c4: metric_card("Tendencia",   trend, "del error")

    tab1, tab2, tab3 = st.tabs(["Evolución del error", "Predicción vs Real", "Importancia variables"])

    with tab1:
        st.plotly_chart(fig_error_evolucion(pred_df), use_container_width=True)

    with tab2:
        if df is not None:
            st.plotly_chart(fig_prediccion_vs_real(df, pred_df), use_container_width=True)

    with tab3:
        meta = load_metadata()
        if meta and "feature_importance" in meta:
            st.plotly_chart(
                fig_feature_importance(meta["feature_importance"]),
                use_container_width=True,
            )
        else:
            st.info("Entrena el modelo para ver la importancia de variables.")

    section("Tabla detallada de predicciones")
    display = confirmed[["fecha", "prediccion", "real", "error_absoluto", "error_pct"]].copy()
    display["fecha"]         = display["fecha"].dt.strftime("%B %Y")
    display["prediccion"]    = display["prediccion"].map("{:,.0f} €".format)
    display["real"]          = display["real"].map("{:,.0f} €".format)
    display["error_absoluto"]= display["error_absoluto"].map("{:,.0f} €".format)
    display["error_pct"]     = display["error_pct"].map("{:.1f}%".format)
    display.columns = ["Mes", "Predicción", "Real", "Error abs.", "Error (%)"]
    st.dataframe(display, use_container_width=True, hide_index=True)
