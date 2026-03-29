"""
App principal — Predictor de Ventas con Reentrenamiento Automático
Ejecutar: streamlit run app.py
"""

import streamlit as st
import pandas as pd
import numpy as np
from pathlib import Path
import sys, time, json, base64, hashlib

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
from utils.pdf_report import generar_informe_pdf

MESES_ES = {
    "January":"Enero","February":"Febrero","March":"Marzo",
    "April":"Abril","May":"Mayo","June":"Junio",
    "July":"Julio","August":"Agosto","September":"Septiembre",
    "October":"Octubre","November":"Noviembre","December":"Diciembre",
}

def mes_es(ts):
    t = pd.Timestamp(ts)
    return f"{MESES_ES.get(t.strftime('%B'), t.strftime('%B'))} {t.year}"

# ── Configuración de página ──────────────────────────────────────────────────
st.set_page_config(
    page_title="Predictor de Ventas",
    page_icon=None,
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── CSS ──────────────────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@300;400;500;600&family=DM+Mono:wght@400;500&display=swap');

html, body, [class*="css"] { font-family: 'DM Sans', sans-serif; }

:root {
    --bg:       #ffffff; --surf:   #f7f6f3; --surf2:  #eeece8;
    --bdr:      #e2dfd8; --bdr2:   #cbc8c1;
    --tx:       #18181b; --tx2:    #6b6860; --tx3:    #a09d97;
    --acc:      #1c3f6e; --acc2:   #2d5ba3;
    --ok:       #16603a; --ok-bg:  #edf7f1;
    --warn:     #7c4a00; --warn-bg:#fdf5e6;
    --err:      #7c1d1d; --err-bg: #fdf0f0;
}
@media (prefers-color-scheme: dark) {
    :root {
        --bg:       #0e0e0d; --surf:   #181816; --surf2:  #212120;
        --bdr:      #2c2c29; --bdr2:   #3a3a36;
        --tx:       #ededea; --tx2:    #9c9a94; --tx3:    #6b6860;
        --acc:      #5b8fd4; --acc2:   #7aaae8;
        --ok:       #4ade80; --ok-bg:  #0a2018;
        --warn:     #fbbf24; --warn-bg:#1a1100;
        --err:      #f87171; --err-bg: #1a0a0a;
    }
}

.stApp { background: var(--bg) !important; }
.main .block-container { padding-top: 2rem; max-width: 1180px; }

section[data-testid="stSidebar"] {
    background: var(--surf) !important;
    border-right: 1px solid var(--bdr) !important;
}
section[data-testid="stSidebar"] * { color: var(--tx) !important; }

h1 { font-size:1.5rem !important; font-weight:600 !important; color:var(--tx) !important; letter-spacing:-.02em; margin-bottom:.2rem !important; }
h2 { font-size:1.1rem !important; font-weight:500 !important; color:var(--tx) !important; }
p, li { color:var(--tx2) !important; font-size:.88rem !important; }

.mc { background:var(--surf); border:1px solid var(--bdr); border-radius:9px; padding:1rem 1.2rem; margin-bottom:.5rem; }
.mc-lbl { font-size:.65rem; font-weight:600; letter-spacing:.1em; text-transform:uppercase; color:var(--tx3); margin-bottom:.35rem; }
.mc-val { font-size:1.5rem; font-weight:600; color:var(--tx); letter-spacing:-.02em; line-height:1.15; }
.mc-sub { font-size:.72rem; color:var(--tx3); margin-top:.2rem; }

.pred-hero { background:var(--surf); border:1px solid var(--bdr); border-top:3px solid var(--acc); border-radius:9px; padding:1.8rem 2.2rem; text-align:center; margin:.5rem 0 1.4rem; }
.pred-lbl  { font-size:.65rem; font-weight:600; letter-spacing:.1em; text-transform:uppercase; color:var(--tx3); margin-bottom:.5rem; }
.pred-amt  { font-size:3rem; font-weight:600; color:var(--acc); letter-spacing:-.04em; line-height:1; }
.pred-ci   { font-size:.78rem; color:var(--tx3); margin-top:.5rem; font-family:'DM Mono',monospace; }

.sec { font-size:.63rem; font-weight:600; letter-spacing:.1em; text-transform:uppercase; color:var(--tx3); border-bottom:1px solid var(--bdr); padding-bottom:.45rem; margin:1.4rem 0 .9rem; }

.badge-ok   { display:inline-block; padding:.18rem .6rem; border-radius:4px; font-size:.68rem; font-weight:600; background:var(--ok-bg);   color:var(--ok); }
.badge-none { display:inline-block; padding:.18rem .6rem; border-radius:4px; font-size:.68rem; font-weight:600; background:var(--surf2); color:var(--tx3); }

.sbrow { display:flex; justify-content:space-between; align-items:center; padding:.42rem 0; border-bottom:1px solid var(--bdr); font-size:.78rem; }
.sbrow:last-child { border-bottom:none; }
.sbk { color:var(--tx3); }
.sbv { color:var(--tx); font-weight:500; font-family:'DM Mono',monospace; font-size:.72rem; }

.sb-logo { font-size:.84rem; font-weight:600; color:var(--tx); letter-spacing:-.01em; margin-bottom:.08rem; }
.sb-ver  { font-size:.65rem; color:var(--tx3); }

.ok-c   { color:var(--ok)   !important; }
.warn-c { color:var(--warn) !important; }
.err-c  { color:var(--err)  !important; }
.acc-c  { color:var(--acc)  !important; }

.stButton > button { font-family:'DM Sans',sans-serif !important; font-weight:500 !important; border-radius:7px !important; font-size:.85rem !important; }
.stRadio label { font-size:.85rem !important; color:var(--tx2) !important; }
.stRadio label:hover { color:var(--tx) !important; }
hr { border-color:var(--bdr) !important; margin:1.4rem 0 !important; }
.stAlert { border-radius:8px !important; font-size:.83rem !important; }
.stTabs [data-baseweb="tab"] { font-family:'DM Sans',sans-serif !important; font-size:.83rem !important; font-weight:500 !important; }
</style>
""", unsafe_allow_html=True)

# ── Auth helpers ─────────────────────────────────────────────────────────────
def _hash(pwd: str) -> str:
    return hashlib.sha256(pwd.encode()).hexdigest()

def _get_pwd_hash():
    return load_config().get("pwd_hash", "")

def _set_pwd_hash(pwd: str):
    cfg = load_config()
    cfg["pwd_hash"] = _hash(pwd)
    save_config(cfg)

def _check_pwd(pwd: str) -> bool:
    stored = _get_pwd_hash()
    return stored and _hash(pwd) == stored

def _pwd_set() -> bool:
    return bool(_get_pwd_hash())

# ── Estado de sesión ─────────────────────────────────────────────────────────
if "historic_df" not in st.session_state:
    st.session_state.historic_df = load_historic()
if "trained" not in st.session_state:
    st.session_state.trained = model_exists()
if "prediction" not in st.session_state:
    st.session_state.prediction = None
if "pred_ci" not in st.session_state:
    st.session_state.pred_ci = None
if "pred_date" not in st.session_state:
    st.session_state.pred_date = None
if "features" not in st.session_state:
    st.session_state.features = None
if "autenticado" not in st.session_state:
    st.session_state.autenticado = False

# ── Cargar config de empresa ─────────────────────────────────────────────────
_cfg = load_config()
if "empresa_nombre" not in st.session_state:
    st.session_state.empresa_nombre = _cfg.get("empresa_nombre", "")
if "empresa_logo" not in st.session_state:
    st.session_state.empresa_logo = _cfg.get("empresa_logo_b64", "")
if "empresa_mime" not in st.session_state:
    st.session_state.empresa_mime = _cfg.get("empresa_logo_mime", "image/png")

# ── Login / Setup inicial ────────────────────────────────────────────────────
if not st.session_state.autenticado:
    st.markdown("""
    <style>
    section[data-testid="stSidebar"] { display: none !important; }
    .login-wrap { max-width: 400px; margin: 6rem auto 0; }
    .login-title { font-size: 1.4rem; font-weight: 600; color: var(--tx); letter-spacing: -.02em; margin-bottom: .25rem; }
    .login-sub   { font-size: .85rem; color: var(--tx3); margin-bottom: 2rem; }
    </style>
    """, unsafe_allow_html=True)

    cfg_logo = load_config()
    if cfg_logo.get("empresa_logo_b64"):
        mime_l = cfg_logo.get("empresa_logo_mime","image/png")
        st.markdown(
            f'<div style="text-align:center;margin-top:3rem">' +
            f'<img src="data:{mime_l};base64,{cfg_logo["empresa_logo_b64"]}" style="max-height:60px;margin-bottom:1.5rem"></div>',
            unsafe_allow_html=True,
        )

    nombre_login = cfg_logo.get("empresa_nombre","Predictor de Ventas")

    col_c = st.columns([1, 2, 1])[1]
    with col_c:
        st.markdown(f'<div class="login-title">{nombre_login}</div>', unsafe_allow_html=True)

        if not _pwd_set():
            st.markdown('<div class="login-sub">Primera vez — crea tu contraseña de acceso.</div>', unsafe_allow_html=True)
            p1 = st.text_input("Nueva contraseña", type="password", key="setup_p1")
            p2 = st.text_input("Repite la contraseña", type="password", key="setup_p2")
            if st.button("Crear contraseña y entrar", type="primary", use_container_width=True):
                if not p1:
                    st.error("La contraseña no puede estar vacía.")
                elif p1 != p2:
                    st.error("Las contraseñas no coinciden.")
                elif len(p1) < 6:
                    st.error("La contraseña debe tener al menos 6 caracteres.")
                else:
                    _set_pwd_hash(p1)
                    st.session_state.autenticado = True
                    st.rerun()
        else:
            st.markdown('<div class="login-sub">Introduce tu contraseña para acceder.</div>', unsafe_allow_html=True)
            pwd_input = st.text_input("Contraseña", type="password", key="login_pwd")
            if st.button("Entrar", type="primary", use_container_width=True):
                if _check_pwd(pwd_input):
                    st.session_state.autenticado = True
                    st.rerun()
                else:
                    st.error("Contraseña incorrecta.")
    st.stop()

# ── Sidebar ──────────────────────────────────────────────────────────────────
with st.sidebar:
    # Logo si existe
    if st.session_state.empresa_logo:
        st.markdown(
            f'<img src="data:{st.session_state.empresa_mime};base64,{st.session_state.empresa_logo}" ' +
            'style="max-height:56px;max-width:160px;margin-bottom:8px;display:block">',
            unsafe_allow_html=True,
        )

    nombre_app = st.session_state.empresa_nombre or "Predictor de Ventas"
    st.markdown(f'<div class="sb-logo">{nombre_app}</div><div class="sb-ver">v1.0 &middot; local</div>', unsafe_allow_html=True)
    st.markdown("---")

    summary = get_model_summary()
    estado  = summary.get("estado", "Sin entrenar")
    st.markdown(f'<span class="{"badge-ok" if estado == "Entrenado" else "badge-none"}">{estado}</span>', unsafe_allow_html=True)

    if estado == "Entrenado":
        st.markdown("<br>", unsafe_allow_html=True)
        for key, label in [
            ("mae","Error medio"),("mape","Error relativo"),("r2","R²"),
            ("n_reentrenamientos","Reentrenamientos"),("ultimo_dato","Último dato"),
        ]:
            st.markdown(
                f'<div class="sbrow"><span class="sbk">{label}</span><span class="sbv">{summary.get(key,"—")}</span></div>',
                unsafe_allow_html=True,
            )

    st.markdown("---")
    page = st.radio("nav", ["Inicio","Cargar datos","Entrenar modelo","Predicción","Registrar venta real","Análisis de errores","Ajustes"], label_visibility="collapsed")

# ── Helpers ──────────────────────────────────────────────────────────────────
def mc(label, value, sub="", css=""):
    st.markdown(f'<div class="mc"><div class="mc-lbl">{label}</div><div class="mc-val {css}">{value}</div>{"<div class=mc-sub>"+sub+"</div>" if sub else ""}</div>', unsafe_allow_html=True)

def sec(title):
    st.markdown(f'<div class="sec">{title}</div>', unsafe_allow_html=True)

# ════════════════════════════════════════════════════════════════════════════
# INICIO
# ════════════════════════════════════════════════════════════════════════════
if page == "Inicio":
    nombre_cab = st.session_state.empresa_nombre or "Predictor de Ventas"
    st.title(nombre_cab)
    st.markdown("Sistema de predicción mensual con reentrenamiento continuo.")

    df = st.session_state.historic_df
    pred_df = load_predictions()

    c1, c2, c3, c4 = st.columns(4)
    with c1: mc("Histórico", str(len(df) if df is not None else 0), "meses cargados")
    with c2: mc("Modelo", "Listo" if st.session_state.trained else "Sin entrenar",
                summary.get("entrenado_el","")[:10] if st.session_state.trained else "ve a Entrenar",
                css="acc-c" if st.session_state.trained else "")
    with c3:
        if pred_df is not None and not pred_df.dropna(subset=["real"]).empty:
            mc("Error medio", f"{pred_df.dropna(subset=['error_pct'])['error_pct'].mean():.1f}%", "últimas predicciones")
        else:
            mc("Error medio", "—", "sin datos aún")
    with c4:
        mc("Ciclos", str(pred_df.dropna(subset=["real"]).shape[0] if pred_df is not None else 0), "meses confirmados")

    if df is not None:
        sec("Evolución de ventas")
        if st.session_state.prediction and st.session_state.pred_date:
            fig = fig_historico_con_prediccion(df, st.session_state.pred_date, st.session_state.prediction, st.session_state.pred_ci or 0)
        else:
            import plotly.graph_objects as go
            fig = go.Figure()
            fig.add_trace(go.Scatter(x=df["fecha"], y=df["ventas"], fill="tozeroy",
                fillcolor="rgba(28,63,110,0.07)", line=dict(color="#1c3f6e", width=2),
                hovertemplate="%{x|%b %Y}: <b>%{y:,.0f} €</b><extra></extra>"))
            fig.update_layout(plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)",
                margin=dict(l=10,r=10,t=10,b=10), height=300,
                yaxis=dict(gridcolor="rgba(148,163,184,0.1)", tickformat=",.0f", ticksuffix=" €"),
                xaxis=dict(showgrid=False))
        st.plotly_chart(fig, use_container_width=True)

    st.markdown("---")
    st.markdown("**Flujo mensual:** Carga datos → Entrena → Predice → Registra venta real → El modelo se actualiza → Repite")

# ════════════════════════════════════════════════════════════════════════════
# CARGAR DATOS
# ════════════════════════════════════════════════════════════════════════════
elif page == "Cargar datos":
    st.title("Cargar datos")
    st.markdown("Sube los ficheros CSV con tu histórico de ventas.")

    with st.expander("Formato esperado de los CSV", expanded=False):
        st.markdown("""
**ventas.csv** (obligatorio):
```
fecha,ventas
2022-01,320000
```
**agentes.csv** (opcional): `fecha, agente, primas_generadas, zona`

**competidores.csv** (opcional): `fecha, precio_competidor, cuota_mercado`

*Fechas: YYYY-MM, YYYY-MM-DD o DD/MM/YYYY*
        """)

    col1, col2, col3 = st.columns(3)
    with col1:
        sec("Ventas — obligatorio")
        ventas_file = st.file_uploader("ventas.csv", type=["csv"], key="ventas_upload")
        if ventas_file:
            try:
                ventas_df = pd.read_csv(ventas_file)
                ok, msg = validate_uploaded_csv(ventas_df)
                if ok:
                    st.success(f"{len(ventas_df)} filas cargadas")
                    st.dataframe(ventas_df.head(4), use_container_width=True)
                else:
                    st.error(msg); ventas_df = None
            except Exception as e:
                st.error(str(e)); ventas_df = None
        else:
            ventas_df = None

    with col2:
        sec("Agentes — opcional")
        hosp_file = st.file_uploader("agentes.csv", type=["csv"], key="hosp_upload")
        if hosp_file:
            try:
                hosp_df = pd.read_csv(hosp_file)
                st.success(f"{len(hosp_df)} filas cargadas")
                st.dataframe(hosp_df.head(4), use_container_width=True)
            except Exception as e:
                st.error(str(e)); hosp_df = None
        else:
            hosp_df = None

    with col3:
        sec("Competidores — opcional")
        comp_file = st.file_uploader("competidores.csv", type=["csv"], key="comp_upload")
        if comp_file:
            try:
                comp_df = pd.read_csv(comp_file)
                st.success(f"{len(comp_df)} filas cargadas")
                st.dataframe(comp_df.head(4), use_container_width=True)
            except Exception as e:
                st.error(str(e)); comp_df = None
        else:
            comp_df = None

    st.markdown("---")
    if ventas_df is not None:
        if st.button("Guardar y preparar datos", type="primary", use_container_width=True):
            with st.spinner("Procesando..."):
                try:
                    merged = load_and_merge_csvs(ventas_df, hosp_df, comp_df)
                    save_historic(merged)
                    st.session_state.historic_df = merged
                    st.success(f"Datos guardados. {len(merged)} meses disponibles.")
                    time.sleep(1); st.rerun()
                except Exception as e:
                    st.error(f"Error: {e}")
    else:
        st.info("Sube al menos el archivo de ventas para continuar.")

# ════════════════════════════════════════════════════════════════════════════
# ENTRENAR MODELO
# ════════════════════════════════════════════════════════════════════════════
elif page == "Entrenar modelo":
    st.title("Entrenar modelo")

    df = st.session_state.historic_df
    if df is None:
        st.warning("Primero carga los datos históricos."); st.stop()

    st.markdown(f"{len(df)} meses disponibles para entrenamiento.")

    col_a, col_b = st.columns([2, 1])
    with col_a:
        sec("Configuración")
        n_splits = st.slider("Folds de validación cruzada temporal", 2, 5, 3,
                             help="Más folds = evaluación más robusta pero más lenta.")
        st.caption("XGBoost con lags temporales, medias móviles, estacionalidad y festivos.")
    with col_b:
        if model_exists():
            sec("Métricas actuales")
            meta = load_metadata()
            if meta:
                m = meta["metrics"]
                st.metric("MAE",  f"{m.get('mae',0):,.0f} €")
                st.metric("MAPE", f"{m.get('mape',0):.1f} %")
                st.metric("R²",   f"{m.get('r2',0):.3f}")

    st.markdown("---")
    if st.button("Entrenar / Reentrenar ahora", type="primary", use_container_width=True):
        with st.spinner("Entrenando modelo..."):
            try:
                X, y, dates, features = prepare_train_data(df)
                result = train_model(X, y, dates, features, n_splits=n_splits)
                st.session_state.trained = True
                st.session_state.features = features
                m = result["metrics"]
                st.success("Modelo entrenado correctamente")
                c1, c2, c3, c4 = st.columns(4)
                with c1: mc("MAE",  f"{m['mae']:,.0f} €",  "error absoluto medio")
                with c2: mc("RMSE", f"{m['rmse']:,.0f} €", "raíz error cuadrático")
                with c3: mc("R²",   f"{m['r2']:.3f}",      "varianza explicada")
                with c4: mc("MAPE", f"{m['mape']:.1f}%",   "error relativo medio")
                sec("Importancia de variables")
                st.plotly_chart(fig_feature_importance(result["metadata"]["feature_importance"]), use_container_width=True)
            except Exception as e:
                st.error(f"Error: {e}"); st.exception(e)

# ════════════════════════════════════════════════════════════════════════════
# PREDICCIÓN
# ════════════════════════════════════════════════════════════════════════════
elif page == "Predicción":
    st.title("Predicción")

    if not st.session_state.trained:
        st.warning("Primero entrena el modelo."); st.stop()
    df = st.session_state.historic_df
    if df is None:
        st.warning("No hay datos cargados."); st.stop()

    if st.button("Generar predicción", type="primary"):
        with st.spinner("Calculando..."):
            try:
                meta = load_metadata()
                features = meta["feature_names"]
                X_pred, next_date = prepare_prediction_row(df, features)
                pred, ci = predict_next_month(X_pred)
                st.session_state.prediction = pred
                st.session_state.pred_ci    = ci
                st.session_state.pred_date  = next_date
                save_prediction_record(next_date, pred)
            except Exception as e:
                st.error(f"Error: {e}"); st.stop()

    if st.session_state.prediction is not None:
        pred      = st.session_state.prediction
        ci        = st.session_state.pred_ci or 0
        next_date = st.session_state.pred_date

        st.markdown(
            f'<div class="pred-hero">'
            f'<div class="pred-lbl">Predicción para {mes_es(next_date)}</div>'
            f'<div class="pred-amt">{pred:,.0f} €</div>'
            f'<div class="pred-ci">Intervalo 80%: {max(0,pred-ci):,.0f} € — {pred+ci:,.0f} €</div>'
            f'</div>',
            unsafe_allow_html=True,
        )

        col1, col2 = st.columns([3, 1])
        with col1:
            sec("Contexto histórico")
            st.plotly_chart(fig_historico_con_prediccion(df, next_date, pred, ci), use_container_width=True)
        with col2:
            meta = load_metadata()
            if meta:
                sec("Precisión del modelo")
                st.plotly_chart(fig_gauge_accuracy(meta["metrics"].get("mape", 15)), use_container_width=True)
                st.caption(f"Basada en {meta['metrics'].get('n_samples','?')} muestras.")

        st.markdown("---")
        sec("Exportar informe")
        nombre_pdf = st.session_state.empresa_nombre or ""
        if nombre_pdf:
            st.caption(f"El informe se generará con el nombre: **{nombre_pdf}**")
        else:
            st.caption("Ve a Ajustes para añadir el nombre de tu empresa al informe.")
        if st.button("Descargar informe PDF", type="secondary"):
            with st.spinner("Generando informe..."):
                try:
                    pdf_bytes = generar_informe_pdf(
                        prediccion=pred,
                        ci=ci,
                        next_date=next_date,
                        df_historico=df,
                        meta=load_metadata(),
                        pred_df=load_predictions(),
                        nombre_empresa=nombre_pdf,
                    )
                    nombre_archivo = f"informe_{mes_es(next_date).replace(' ','_').lower()}.pdf"
                    st.download_button(
                        label="Guardar PDF",
                        data=pdf_bytes,
                        file_name=nombre_archivo,
                        mime="application/pdf",
                        type="primary",
                        use_container_width=True,
                    )
                except Exception as e:
                    st.error(f"Error generando el PDF: {e}")
    else:
        st.info("Pulsa el botón para generar la predicción del mes siguiente.")

# ════════════════════════════════════════════════════════════════════════════
# REGISTRAR VENTA REAL
# ════════════════════════════════════════════════════════════════════════════
elif page == "Registrar venta real":
    st.title("Registrar venta real")
    st.markdown("Introduce la venta real del mes cerrado. El modelo se reentrenará automáticamente.")

    pred_df = load_predictions()
    pendientes = pred_df[pred_df["real"].isna()]["fecha"].tolist() if pred_df is not None else []

    col1, col2 = st.columns(2)
    with col1:
        sec("Datos del mes")
        if pendientes:
            fechas_str = [mes_es(f) for f in pendientes]
            sel = st.selectbox("Mes con predicción pendiente", options=fechas_str)
            fecha_sel = pendientes[fechas_str.index(sel)]
            pred_val = pred_df[pred_df["fecha"] == fecha_sel]["prediccion"].values[0]
            st.info(f"Predicción registrada: **{pred_val:,.0f} €**")
        else:
            fecha_sel = st.date_input("Mes (cualquier día del mes)").replace(day=1)
            pred_val = st.number_input("Predicción que hiciste (€)", min_value=0.0, step=1000.0)

        venta_real = st.number_input("Venta real obtenida (€)", min_value=0.0, step=1000.0,
                                     help="Total de ventas del mes cerrado.")

    with col2:
        if venta_real > 0 and pred_val > 0:
            sec("Vista previa del error")
            error_abs = abs(venta_real - pred_val)
            error_pct = error_abs / venta_real * 100
            css   = "ok-c" if error_pct <= 10 else "warn-c" if error_pct <= 20 else "err-c"
            label = "Excelente" if error_pct <= 10 else "Mejorable" if error_pct <= 20 else "Alto"
            mc("Error absoluto",  f"{error_abs:,.0f} €", css=css)
            mc("Error relativo",  f"{error_pct:.1f}%",   sub=label, css=css)

    st.markdown("---")
    if st.button("Guardar y reentrenar modelo", type="primary", use_container_width=True):
        if venta_real <= 0:
            st.error("Introduce una venta real mayor que 0.")
        else:
            with st.spinner("Guardando y reentrenando..."):
                try:
                    df_updated = append_real_sale(str(fecha_sel), venta_real, pred_val)
                    st.session_state.historic_df = df_updated
                    X, y, dates, features = prepare_train_data(df_updated)
                    result = train_model(X, y, dates, features)
                    st.session_state.trained  = True
                    st.session_state.features = features
                    st.session_state.prediction = None
                    st.session_state.pred_ci    = None
                    st.session_state.pred_date  = None
                    m = result["metrics"]
                    st.success(f"Modelo actualizado. MAE: {m['mae']:,.0f} € — MAPE: {m['mape']:.1f}%")
                except Exception as e:
                    st.error(f"Error: {e}"); st.exception(e)

# ════════════════════════════════════════════════════════════════════════════
# ANÁLISIS DE ERRORES
# ════════════════════════════════════════════════════════════════════════════
elif page == "Análisis de errores":
    st.title("Análisis del rendimiento")

    pred_df = load_predictions()
    df      = st.session_state.historic_df

    if pred_df is None or pred_df.dropna(subset=["real"]).empty:
        st.info("Sin predicciones confirmadas. Registra al menos una venta real para ver el análisis.")
        st.stop()

    confirmed = pred_df.dropna(subset=["real"])
    mean_err  = confirmed["error_pct"].mean()
    best_err  = confirmed["error_pct"].min()
    worst_err = confirmed["error_pct"].max()
    trend     = "Mejorando" if len(confirmed) > 1 and confirmed["error_pct"].iloc[-1] < confirmed["error_pct"].iloc[0] else "Estable"

    c1, c2, c3, c4 = st.columns(4)
    with c1: mc("Error medio",  f"{mean_err:.1f}%",  f"en {len(confirmed)} meses")
    with c2: mc("Mejor mes",    f"{best_err:.1f}%",  "mínimo error")
    with c3: mc("Peor mes",     f"{worst_err:.1f}%", "máximo error")
    with c4: mc("Tendencia",    trend,               "del error")

    tab1, tab2, tab3 = st.tabs(["Evolución del error", "Predicción vs Real", "Variables"])
    with tab1: st.plotly_chart(fig_error_evolucion(pred_df), use_container_width=True)
    with tab2:
        if df is not None: st.plotly_chart(fig_prediccion_vs_real(df, pred_df), use_container_width=True)
    with tab3:
        meta = load_metadata()
        if meta and "feature_importance" in meta:
            st.plotly_chart(fig_feature_importance(meta["feature_importance"]), use_container_width=True)
        else:
            st.info("Entrena el modelo para ver la importancia de variables.")

    sec("Detalle por mes")
    display = confirmed[["fecha","prediccion","real","error_absoluto","error_pct"]].copy()
    display["fecha"]          = display["fecha"].apply(mes_es)
    display["prediccion"]     = display["prediccion"].map("{:,.0f} €".format)
    display["real"]           = display["real"].map("{:,.0f} €".format)
    display["error_absoluto"] = display["error_absoluto"].map("{:,.0f} €".format)
    display["error_pct"]      = display["error_pct"].map("{:.1f}%".format)
    display.columns = ["Mes","Predicción","Real","Error abs.","Error (%)"]
    st.dataframe(display, use_container_width=True, hide_index=True)


# ════════════════════════════════════════════════════════════════════════════
# AJUSTES
# ════════════════════════════════════════════════════════════════════════════
elif page == "Ajustes":
    st.title("Ajustes")
    st.markdown("Personaliza la aplicación con el nombre y logo de tu empresa.")

    cfg = load_config()
    sec("Identidad de la empresa")

    col1, col2 = st.columns([2, 1])
    with col1:
        nombre = st.text_input(
            "Nombre de la empresa",
            value=cfg.get("empresa_nombre", ""),
            placeholder="Ej: Aseguradora del Norte",
        )
        sector = st.text_input(
            "Sector o descripción corta",
            value=cfg.get("empresa_sector", ""),
            placeholder="Ej: Correduría de seguros",
        )
    with col2:
        logo_file = st.file_uploader("Logo (PNG o JPG)", type=["png","jpg","jpeg"], key="logo_upload")
        if logo_file:
            img_bytes = logo_file.read()
            img_b64   = base64.b64encode(img_bytes).decode()
            ext       = logo_file.name.split(".")[-1].lower()
            mime      = "image/png" if ext == "png" else "image/jpeg"
            st.markdown(
                f'<img src="data:{mime};base64,{img_b64}" style="max-height:80px;max-width:180px;border-radius:6px;margin-top:8px">',
                unsafe_allow_html=True,
            )
        elif cfg.get("empresa_logo_b64"):
            mime = cfg.get("empresa_logo_mime", "image/png")
            st.markdown(
                f'<img src="data:{mime};base64,{cfg["empresa_logo_b64"]}" style="max-height:80px;max-width:180px;border-radius:6px;margin-top:8px">',
                unsafe_allow_html=True,
            )
            st.caption("Logo actual guardado")

    st.markdown("---")
    if st.button("Guardar ajustes", type="primary"):
        cfg["empresa_nombre"] = nombre
        cfg["empresa_sector"] = sector
        if logo_file:
            img_bytes = logo_file.read() if logo_file.tell() == 0 else img_bytes
            cfg["empresa_logo_b64"]  = img_b64
            cfg["empresa_logo_mime"] = mime
        save_config(cfg)
        st.session_state.empresa_nombre = nombre
        st.session_state.empresa_logo   = cfg.get("empresa_logo_b64","")
        st.session_state.empresa_mime   = cfg.get("empresa_logo_mime","image/png")
        st.success("Ajustes guardados. Recarga la página para ver los cambios en el sidebar.")
        time.sleep(1)
        st.rerun()

    st.markdown("---")
    sec("Cambiar contraseña")
    with st.expander("Cambiar contraseña de acceso", expanded=False):
        pwd_actual = st.text_input("Contraseña actual", type="password", key="pwd_old")
        pwd_nueva  = st.text_input("Nueva contraseña",  type="password", key="pwd_new1")
        pwd_rep    = st.text_input("Repite la nueva contraseña", type="password", key="pwd_new2")
        if st.button("Actualizar contraseña", type="secondary"):
            if not _check_pwd(pwd_actual):
                st.error("La contraseña actual no es correcta.")
            elif not pwd_nueva:
                st.error("La nueva contraseña no puede estar vacía.")
            elif len(pwd_nueva) < 6:
                st.error("La contraseña debe tener al menos 6 caracteres.")
            elif pwd_nueva != pwd_rep:
                st.error("Las contraseñas nuevas no coinciden.")
            else:
                _set_pwd_hash(pwd_nueva)
                st.success("Contraseña actualizada correctamente.")

    st.markdown("---")
    sec("Cerrar sesión")
    if st.button("Cerrar sesión", type="secondary"):
        st.session_state.autenticado = False
        st.rerun()    --warn:     #7c4a00; --warn-bg:#fdf5e6;
    --err:      #7c1d1d; --err-bg: #fdf0f0;
}
@media (prefers-color-scheme: dark) {
    :root {
        --bg:       #0e0e0d; --surf:   #181816; --surf2:  #212120;
        --bdr:      #2c2c29; --bdr2:   #3a3a36;
        --tx:       #ededea; --tx2:    #9c9a94; --tx3:    #6b6860;
        --acc:      #5b8fd4; --acc2:   #7aaae8;
        --ok:       #4ade80; --ok-bg:  #0a2018;
        --warn:     #fbbf24; --warn-bg:#1a1100;
        --err:      #f87171; --err-bg: #1a0a0a;
    }
}

.stApp { background: var(--bg) !important; }
.main .block-container { padding-top: 2rem; max-width: 1180px; }

section[data-testid="stSidebar"] {
    background: var(--surf) !important;
    border-right: 1px solid var(--bdr) !important;
}
section[data-testid="stSidebar"] * { color: var(--tx) !important; }

h1 { font-size:1.5rem !important; font-weight:600 !important; color:var(--tx) !important; letter-spacing:-.02em; margin-bottom:.2rem !important; }
h2 { font-size:1.1rem !important; font-weight:500 !important; color:var(--tx) !important; }
p, li { color:var(--tx2) !important; font-size:.88rem !important; }

.mc { background:var(--surf); border:1px solid var(--bdr); border-radius:9px; padding:1rem 1.2rem; margin-bottom:.5rem; }
.mc-lbl { font-size:.65rem; font-weight:600; letter-spacing:.1em; text-transform:uppercase; color:var(--tx3); margin-bottom:.35rem; }
.mc-val { font-size:1.5rem; font-weight:600; color:var(--tx); letter-spacing:-.02em; line-height:1.15; }
.mc-sub { font-size:.72rem; color:var(--tx3); margin-top:.2rem; }

.pred-hero { background:var(--surf); border:1px solid var(--bdr); border-top:3px solid var(--acc); border-radius:9px; padding:1.8rem 2.2rem; text-align:center; margin:.5rem 0 1.4rem; }
.pred-lbl  { font-size:.65rem; font-weight:600; letter-spacing:.1em; text-transform:uppercase; color:var(--tx3); margin-bottom:.5rem; }
.pred-amt  { font-size:3rem; font-weight:600; color:var(--acc); letter-spacing:-.04em; line-height:1; }
.pred-ci   { font-size:.78rem; color:var(--tx3); margin-top:.5rem; font-family:'DM Mono',monospace; }

.sec { font-size:.63rem; font-weight:600; letter-spacing:.1em; text-transform:uppercase; color:var(--tx3); border-bottom:1px solid var(--bdr); padding-bottom:.45rem; margin:1.4rem 0 .9rem; }

.badge-ok   { display:inline-block; padding:.18rem .6rem; border-radius:4px; font-size:.68rem; font-weight:600; background:var(--ok-bg);   color:var(--ok); }
.badge-none { display:inline-block; padding:.18rem .6rem; border-radius:4px; font-size:.68rem; font-weight:600; background:var(--surf2); color:var(--tx3); }

.sbrow { display:flex; justify-content:space-between; align-items:center; padding:.42rem 0; border-bottom:1px solid var(--bdr); font-size:.78rem; }
.sbrow:last-child { border-bottom:none; }
.sbk { color:var(--tx3); }
.sbv { color:var(--tx); font-weight:500; font-family:'DM Mono',monospace; font-size:.72rem; }

.sb-logo { font-size:.84rem; font-weight:600; color:var(--tx); letter-spacing:-.01em; margin-bottom:.08rem; }
.sb-ver  { font-size:.65rem; color:var(--tx3); }

.ok-c   { color:var(--ok)   !important; }
.warn-c { color:var(--warn) !important; }
.err-c  { color:var(--err)  !important; }
.acc-c  { color:var(--acc)  !important; }

.stButton > button { font-family:'DM Sans',sans-serif !important; font-weight:500 !important; border-radius:7px !important; font-size:.85rem !important; }
.stRadio label { font-size:.85rem !important; color:var(--tx2) !important; }
.stRadio label:hover { color:var(--tx) !important; }
hr { border-color:var(--bdr) !important; margin:1.4rem 0 !important; }
.stAlert { border-radius:8px !important; font-size:.83rem !important; }
.stTabs [data-baseweb="tab"] { font-family:'DM Sans',sans-serif !important; font-size:.83rem !important; font-weight:500 !important; }
</style>
""", unsafe_allow_html=True)

# ── Estado de sesión ─────────────────────────────────────────────────────────
if "historic_df" not in st.session_state:
    st.session_state.historic_df = load_historic()
if "trained" not in st.session_state:
    st.session_state.trained = model_exists()
if "prediction" not in st.session_state:
    st.session_state.prediction = None
if "pred_ci" not in st.session_state:
    st.session_state.pred_ci = None
if "pred_date" not in st.session_state:
    st.session_state.pred_date = None
if "features" not in st.session_state:
    st.session_state.features = None

# ── Cargar config de empresa ─────────────────────────────────────────────────
_cfg = load_config()
if "empresa_nombre" not in st.session_state:
    st.session_state.empresa_nombre = _cfg.get("empresa_nombre", "")
if "empresa_logo" not in st.session_state:
    st.session_state.empresa_logo = _cfg.get("empresa_logo_b64", "")
if "empresa_mime" not in st.session_state:
    st.session_state.empresa_mime = _cfg.get("empresa_logo_mime", "image/png")

# ── Sidebar ──────────────────────────────────────────────────────────────────
with st.sidebar:
    # Logo si existe
    if st.session_state.empresa_logo:
        st.markdown(
            f'<img src="data:{st.session_state.empresa_mime};base64,{st.session_state.empresa_logo}" ' +
            'style="max-height:56px;max-width:160px;margin-bottom:8px;display:block">',
            unsafe_allow_html=True,
        )

    nombre_app = st.session_state.empresa_nombre or "Predictor de Ventas"
    st.markdown(f'<div class="sb-logo">{nombre_app}</div><div class="sb-ver">v1.0 &middot; local</div>', unsafe_allow_html=True)
    st.markdown("---")

    summary = get_model_summary()
    estado  = summary.get("estado", "Sin entrenar")
    st.markdown(f'<span class="{"badge-ok" if estado == "Entrenado" else "badge-none"}">{estado}</span>', unsafe_allow_html=True)

    if estado == "Entrenado":
        st.markdown("<br>", unsafe_allow_html=True)
        for key, label in [
            ("mae","Error medio"),("mape","Error relativo"),("r2","R²"),
            ("n_reentrenamientos","Reentrenamientos"),("ultimo_dato","Último dato"),
        ]:
            st.markdown(
                f'<div class="sbrow"><span class="sbk">{label}</span><span class="sbv">{summary.get(key,"—")}</span></div>',
                unsafe_allow_html=True,
            )

    st.markdown("---")
    page = st.radio("nav", ["Inicio","Cargar datos","Entrenar modelo","Predicción","Registrar venta real","Análisis de errores","Ajustes"], label_visibility="collapsed")

# ── Helpers ──────────────────────────────────────────────────────────────────
def mc(label, value, sub="", css=""):
    st.markdown(f'<div class="mc"><div class="mc-lbl">{label}</div><div class="mc-val {css}">{value}</div>{"<div class=mc-sub>"+sub+"</div>" if sub else ""}</div>', unsafe_allow_html=True)

def sec(title):
    st.markdown(f'<div class="sec">{title}</div>', unsafe_allow_html=True)

# ════════════════════════════════════════════════════════════════════════════
# INICIO
# ════════════════════════════════════════════════════════════════════════════
if page == "Inicio":
    nombre_cab = st.session_state.empresa_nombre or "Predictor de Ventas"
    st.title(nombre_cab)
    st.markdown("Sistema de predicción mensual con reentrenamiento continuo.")

    df = st.session_state.historic_df
    pred_df = load_predictions()

    c1, c2, c3, c4 = st.columns(4)
    with c1: mc("Histórico", str(len(df) if df is not None else 0), "meses cargados")
    with c2: mc("Modelo", "Listo" if st.session_state.trained else "Sin entrenar",
                summary.get("entrenado_el","")[:10] if st.session_state.trained else "ve a Entrenar",
                css="acc-c" if st.session_state.trained else "")
    with c3:
        if pred_df is not None and not pred_df.dropna(subset=["real"]).empty:
            mc("Error medio", f"{pred_df.dropna(subset=['error_pct'])['error_pct'].mean():.1f}%", "últimas predicciones")
        else:
            mc("Error medio", "—", "sin datos aún")
    with c4:
        mc("Ciclos", str(pred_df.dropna(subset=["real"]).shape[0] if pred_df is not None else 0), "meses confirmados")

    if df is not None:
        sec("Evolución de ventas")
        if st.session_state.prediction and st.session_state.pred_date:
            fig = fig_historico_con_prediccion(df, st.session_state.pred_date, st.session_state.prediction, st.session_state.pred_ci or 0)
        else:
            import plotly.graph_objects as go
            fig = go.Figure()
            fig.add_trace(go.Scatter(x=df["fecha"], y=df["ventas"], fill="tozeroy",
                fillcolor="rgba(28,63,110,0.07)", line=dict(color="#1c3f6e", width=2),
                hovertemplate="%{x|%b %Y}: <b>%{y:,.0f} €</b><extra></extra>"))
            fig.update_layout(plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)",
                margin=dict(l=10,r=10,t=10,b=10), height=300,
                yaxis=dict(gridcolor="rgba(148,163,184,0.1)", tickformat=",.0f", ticksuffix=" €"),
                xaxis=dict(showgrid=False))
        st.plotly_chart(fig, use_container_width=True)

    st.markdown("---")
    st.markdown("**Flujo mensual:** Carga datos → Entrena → Predice → Registra venta real → El modelo se actualiza → Repite")

# ════════════════════════════════════════════════════════════════════════════
# CARGAR DATOS
# ════════════════════════════════════════════════════════════════════════════
elif page == "Cargar datos":
    st.title("Cargar datos")
    st.markdown("Sube los ficheros CSV con tu histórico de ventas.")

    with st.expander("Formato esperado de los CSV", expanded=False):
        st.markdown("""
**ventas.csv** (obligatorio):
```
fecha,ventas
2022-01,320000
```
**agentes.csv** (opcional): `fecha, agente, primas_generadas, zona`

**competidores.csv** (opcional): `fecha, precio_competidor, cuota_mercado`

*Fechas: YYYY-MM, YYYY-MM-DD o DD/MM/YYYY*
        """)

    col1, col2, col3 = st.columns(3)
    with col1:
        sec("Ventas — obligatorio")
        ventas_file = st.file_uploader("ventas.csv", type=["csv"], key="ventas_upload")
        if ventas_file:
            try:
                ventas_df = pd.read_csv(ventas_file)
                ok, msg = validate_uploaded_csv(ventas_df)
                if ok:
                    st.success(f"{len(ventas_df)} filas cargadas")
                    st.dataframe(ventas_df.head(4), use_container_width=True)
                else:
                    st.error(msg); ventas_df = None
            except Exception as e:
                st.error(str(e)); ventas_df = None
        else:
            ventas_df = None

    with col2:
        sec("Agentes — opcional")
        hosp_file = st.file_uploader("agentes.csv", type=["csv"], key="hosp_upload")
        if hosp_file:
            try:
                hosp_df = pd.read_csv(hosp_file)
                st.success(f"{len(hosp_df)} filas cargadas")
                st.dataframe(hosp_df.head(4), use_container_width=True)
            except Exception as e:
                st.error(str(e)); hosp_df = None
        else:
            hosp_df = None

    with col3:
        sec("Competidores — opcional")
        comp_file = st.file_uploader("competidores.csv", type=["csv"], key="comp_upload")
        if comp_file:
            try:
                comp_df = pd.read_csv(comp_file)
                st.success(f"{len(comp_df)} filas cargadas")
                st.dataframe(comp_df.head(4), use_container_width=True)
            except Exception as e:
                st.error(str(e)); comp_df = None
        else:
            comp_df = None

    st.markdown("---")
    if ventas_df is not None:
        if st.button("Guardar y preparar datos", type="primary", use_container_width=True):
            with st.spinner("Procesando..."):
                try:
                    merged = load_and_merge_csvs(ventas_df, hosp_df, comp_df)
                    save_historic(merged)
                    st.session_state.historic_df = merged
                    st.success(f"Datos guardados. {len(merged)} meses disponibles.")
                    time.sleep(1); st.rerun()
                except Exception as e:
                    st.error(f"Error: {e}")
    else:
        st.info("Sube al menos el archivo de ventas para continuar.")

# ════════════════════════════════════════════════════════════════════════════
# ENTRENAR MODELO
# ════════════════════════════════════════════════════════════════════════════
elif page == "Entrenar modelo":
    st.title("Entrenar modelo")

    df = st.session_state.historic_df
    if df is None:
        st.warning("Primero carga los datos históricos."); st.stop()

    st.markdown(f"{len(df)} meses disponibles para entrenamiento.")

    col_a, col_b = st.columns([2, 1])
    with col_a:
        sec("Configuración")
        n_splits = st.slider("Folds de validación cruzada temporal", 2, 5, 3,
                             help="Más folds = evaluación más robusta pero más lenta.")
        st.caption("XGBoost con lags temporales, medias móviles, estacionalidad y festivos.")
    with col_b:
        if model_exists():
            sec("Métricas actuales")
            meta = load_metadata()
            if meta:
                m = meta["metrics"]
                st.metric("MAE",  f"{m.get('mae',0):,.0f} €")
                st.metric("MAPE", f"{m.get('mape',0):.1f} %")
                st.metric("R²",   f"{m.get('r2',0):.3f}")

    st.markdown("---")
    if st.button("Entrenar / Reentrenar ahora", type="primary", use_container_width=True):
        with st.spinner("Entrenando modelo..."):
            try:
                X, y, dates, features = prepare_train_data(df)
                result = train_model(X, y, dates, features, n_splits=n_splits)
                st.session_state.trained = True
                st.session_state.features = features
                m = result["metrics"]
                st.success("Modelo entrenado correctamente")
                c1, c2, c3, c4 = st.columns(4)
                with c1: mc("MAE",  f"{m['mae']:,.0f} €",  "error absoluto medio")
                with c2: mc("RMSE", f"{m['rmse']:,.0f} €", "raíz error cuadrático")
                with c3: mc("R²",   f"{m['r2']:.3f}",      "varianza explicada")
                with c4: mc("MAPE", f"{m['mape']:.1f}%",   "error relativo medio")
                sec("Importancia de variables")
                st.plotly_chart(fig_feature_importance(result["metadata"]["feature_importance"]), use_container_width=True)
            except Exception as e:
                st.error(f"Error: {e}"); st.exception(e)

# ════════════════════════════════════════════════════════════════════════════
# PREDICCIÓN
# ════════════════════════════════════════════════════════════════════════════
elif page == "Predicción":
    st.title("Predicción")

    if not st.session_state.trained:
        st.warning("Primero entrena el modelo."); st.stop()
    df = st.session_state.historic_df
    if df is None:
        st.warning("No hay datos cargados."); st.stop()

    if st.button("Generar predicción", type="primary"):
        with st.spinner("Calculando..."):
            try:
                meta = load_metadata()
                features = meta["feature_names"]
                X_pred, next_date = prepare_prediction_row(df, features)
                pred, ci = predict_next_month(X_pred)
                st.session_state.prediction = pred
                st.session_state.pred_ci    = ci
                st.session_state.pred_date  = next_date
                save_prediction_record(next_date, pred)
            except Exception as e:
                st.error(f"Error: {e}"); st.stop()

    if st.session_state.prediction is not None:
        pred      = st.session_state.prediction
        ci        = st.session_state.pred_ci or 0
        next_date = st.session_state.pred_date

        st.markdown(
            f'<div class="pred-hero">'
            f'<div class="pred-lbl">Predicción para {mes_es(next_date)}</div>'
            f'<div class="pred-amt">{pred:,.0f} €</div>'
            f'<div class="pred-ci">Intervalo 80%: {max(0,pred-ci):,.0f} € — {pred+ci:,.0f} €</div>'
            f'</div>',
            unsafe_allow_html=True,
        )

        col1, col2 = st.columns([3, 1])
        with col1:
            sec("Contexto histórico")
            st.plotly_chart(fig_historico_con_prediccion(df, next_date, pred, ci), use_container_width=True)
        with col2:
            meta = load_metadata()
            if meta:
                sec("Precisión del modelo")
                st.plotly_chart(fig_gauge_accuracy(meta["metrics"].get("mape", 15)), use_container_width=True)
                st.caption(f"Basada en {meta['metrics'].get('n_samples','?')} muestras.")

        st.markdown("---")
        sec("Exportar informe")
        nombre_pdf = st.session_state.empresa_nombre or ""
        if nombre_pdf:
            st.caption(f"El informe se generará con el nombre: **{nombre_pdf}**")
        else:
            st.caption("Ve a Ajustes para añadir el nombre de tu empresa al informe.")
        if st.button("Descargar informe PDF", type="secondary"):
            with st.spinner("Generando informe..."):
                try:
                    pdf_bytes = generar_informe_pdf(
                        prediccion=pred,
                        ci=ci,
                        next_date=next_date,
                        df_historico=df,
                        meta=load_metadata(),
                        pred_df=load_predictions(),
                        nombre_empresa=nombre_pdf,
                    )
                    nombre_archivo = f"informe_{mes_es(next_date).replace(' ','_').lower()}.pdf"
                    st.download_button(
                        label="Guardar PDF",
                        data=pdf_bytes,
                        file_name=nombre_archivo,
                        mime="application/pdf",
                        type="primary",
                        use_container_width=True,
                    )
                except Exception as e:
                    st.error(f"Error generando el PDF: {e}")
    else:
        st.info("Pulsa el botón para generar la predicción del mes siguiente.")

# ════════════════════════════════════════════════════════════════════════════
# REGISTRAR VENTA REAL
# ════════════════════════════════════════════════════════════════════════════
elif page == "Registrar venta real":
    st.title("Registrar venta real")
    st.markdown("Introduce la venta real del mes cerrado. El modelo se reentrenará automáticamente.")

    pred_df = load_predictions()
    pendientes = pred_df[pred_df["real"].isna()]["fecha"].tolist() if pred_df is not None else []

    col1, col2 = st.columns(2)
    with col1:
        sec("Datos del mes")
        if pendientes:
            fechas_str = [mes_es(f) for f in pendientes]
            sel = st.selectbox("Mes con predicción pendiente", options=fechas_str)
            fecha_sel = pendientes[fechas_str.index(sel)]
            pred_val = pred_df[pred_df["fecha"] == fecha_sel]["prediccion"].values[0]
            st.info(f"Predicción registrada: **{pred_val:,.0f} €**")
        else:
            fecha_sel = st.date_input("Mes (cualquier día del mes)").replace(day=1)
            pred_val = st.number_input("Predicción que hiciste (€)", min_value=0.0, step=1000.0)

        venta_real = st.number_input("Venta real obtenida (€)", min_value=0.0, step=1000.0,
                                     help="Total de ventas del mes cerrado.")

    with col2:
        if venta_real > 0 and pred_val > 0:
            sec("Vista previa del error")
            error_abs = abs(venta_real - pred_val)
            error_pct = error_abs / venta_real * 100
            css   = "ok-c" if error_pct <= 10 else "warn-c" if error_pct <= 20 else "err-c"
            label = "Excelente" if error_pct <= 10 else "Mejorable" if error_pct <= 20 else "Alto"
            mc("Error absoluto",  f"{error_abs:,.0f} €", css=css)
            mc("Error relativo",  f"{error_pct:.1f}%",   sub=label, css=css)

    st.markdown("---")
    if st.button("Guardar y reentrenar modelo", type="primary", use_container_width=True):
        if venta_real <= 0:
            st.error("Introduce una venta real mayor que 0.")
        else:
            with st.spinner("Guardando y reentrenando..."):
                try:
                    df_updated = append_real_sale(str(fecha_sel), venta_real, pred_val)
                    st.session_state.historic_df = df_updated
                    X, y, dates, features = prepare_train_data(df_updated)
                    result = train_model(X, y, dates, features)
                    st.session_state.trained  = True
                    st.session_state.features = features
                    st.session_state.prediction = None
                    st.session_state.pred_ci    = None
                    st.session_state.pred_date  = None
                    m = result["metrics"]
                    st.success(f"Modelo actualizado. MAE: {m['mae']:,.0f} € — MAPE: {m['mape']:.1f}%")
                except Exception as e:
                    st.error(f"Error: {e}"); st.exception(e)

# ════════════════════════════════════════════════════════════════════════════
# ANÁLISIS DE ERRORES
# ════════════════════════════════════════════════════════════════════════════
elif page == "Análisis de errores":
    st.title("Análisis del rendimiento")

    pred_df = load_predictions()
    df      = st.session_state.historic_df

    if pred_df is None or pred_df.dropna(subset=["real"]).empty:
        st.info("Sin predicciones confirmadas. Registra al menos una venta real para ver el análisis.")
        st.stop()

    confirmed = pred_df.dropna(subset=["real"])
    mean_err  = confirmed["error_pct"].mean()
    best_err  = confirmed["error_pct"].min()
    worst_err = confirmed["error_pct"].max()
    trend     = "Mejorando" if len(confirmed) > 1 and confirmed["error_pct"].iloc[-1] < confirmed["error_pct"].iloc[0] else "Estable"

    c1, c2, c3, c4 = st.columns(4)
    with c1: mc("Error medio",  f"{mean_err:.1f}%",  f"en {len(confirmed)} meses")
    with c2: mc("Mejor mes",    f"{best_err:.1f}%",  "mínimo error")
    with c3: mc("Peor mes",     f"{worst_err:.1f}%", "máximo error")
    with c4: mc("Tendencia",    trend,               "del error")

    tab1, tab2, tab3 = st.tabs(["Evolución del error", "Predicción vs Real", "Variables"])
    with tab1: st.plotly_chart(fig_error_evolucion(pred_df), use_container_width=True)
    with tab2:
        if df is not None: st.plotly_chart(fig_prediccion_vs_real(df, pred_df), use_container_width=True)
    with tab3:
        meta = load_metadata()
        if meta and "feature_importance" in meta:
            st.plotly_chart(fig_feature_importance(meta["feature_importance"]), use_container_width=True)
        else:
            st.info("Entrena el modelo para ver la importancia de variables.")

    sec("Detalle por mes")
    display = confirmed[["fecha","prediccion","real","error_absoluto","error_pct"]].copy()
    display["fecha"]          = display["fecha"].apply(mes_es)
    display["prediccion"]     = display["prediccion"].map("{:,.0f} €".format)
    display["real"]           = display["real"].map("{:,.0f} €".format)
    display["error_absoluto"] = display["error_absoluto"].map("{:,.0f} €".format)
    display["error_pct"]      = display["error_pct"].map("{:.1f}%".format)
    display.columns = ["Mes","Predicción","Real","Error abs.","Error (%)"]
    st.dataframe(display, use_container_width=True, hide_index=True)


# ════════════════════════════════════════════════════════════════════════════
# AJUSTES
# ════════════════════════════════════════════════════════════════════════════
elif page == "Ajustes":
    st.title("Ajustes")
    st.markdown("Personaliza la aplicación con el nombre y logo de tu empresa.")

    cfg = load_config()
    sec("Identidad de la empresa")

    col1, col2 = st.columns([2, 1])
    with col1:
        nombre = st.text_input(
            "Nombre de la empresa",
            value=cfg.get("empresa_nombre", ""),
            placeholder="Ej: Aseguradora del Norte",
        )
        sector = st.text_input(
            "Sector o descripción corta",
            value=cfg.get("empresa_sector", ""),
            placeholder="Ej: Correduría de seguros",
        )
    with col2:
        logo_file = st.file_uploader("Logo (PNG o JPG)", type=["png","jpg","jpeg"], key="logo_upload")
        if logo_file:
            img_bytes = logo_file.read()
            img_b64   = base64.b64encode(img_bytes).decode()
            ext       = logo_file.name.split(".")[-1].lower()
            mime      = "image/png" if ext == "png" else "image/jpeg"
            st.markdown(
                f'<img src="data:{mime};base64,{img_b64}" style="max-height:80px;max-width:180px;border-radius:6px;margin-top:8px">',
                unsafe_allow_html=True,
            )
        elif cfg.get("empresa_logo_b64"):
            mime = cfg.get("empresa_logo_mime", "image/png")
            st.markdown(
                f'<img src="data:{mime};base64,{cfg["empresa_logo_b64"]}" style="max-height:80px;max-width:180px;border-radius:6px;margin-top:8px">',
                unsafe_allow_html=True,
            )
            st.caption("Logo actual guardado")

    st.markdown("---")
    if st.button("Guardar ajustes", type="primary"):
        cfg["empresa_nombre"] = nombre
        cfg["empresa_sector"] = sector
        if logo_file:
            img_bytes = logo_file.read() if logo_file.tell() == 0 else img_bytes
            cfg["empresa_logo_b64"]  = img_b64
            cfg["empresa_logo_mime"] = mime
        save_config(cfg)
        st.session_state.empresa_nombre = nombre
        st.session_state.empresa_logo   = cfg.get("empresa_logo_b64","")
        st.session_state.empresa_mime   = cfg.get("empresa_logo_mime","image/png")
        st.success("Ajustes guardados. Recarga la página para ver los cambios en el sidebar.")
        time.sleep(1)
        st.rerun()
