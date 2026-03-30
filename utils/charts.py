"""
Módulo de visualizaciones con Plotly para la app Streamlit.
"""

import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots

# Paleta corporativa
C_PRIMARY   = "#4F6EF7"
C_SECONDARY = "#10B981"
C_WARNING   = "#F59E0B"
C_DANGER    = "#EF4444"
C_GRAY      = "#94A3B8"
C_BG        = "rgba(0,0,0,0)"
FONT_FAMILY = "Inter, sans-serif"

LAYOUT_BASE = dict(
    font_family=FONT_FAMILY,
    plot_bgcolor=C_BG,
    paper_bgcolor=C_BG,
    margin=dict(l=10, r=10, t=40, b=10),
    xaxis=dict(showgrid=False, zeroline=False),
    yaxis=dict(gridcolor="rgba(148,163,184,0.15)", zeroline=False),
    legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
)

def fig_historico_con_prediccion(
    df: pd.DataFrame,
    next_date,
    prediccion: float,
    ci: float,
) -> go.Figure:
    """
    Serie histórica de ventas + predicción del mes siguiente con banda de confianza.
    """
    fig = go.Figure()

    # Área bajo la curva histórica
    fig.add_trace(go.Scatter(
        x=df["fecha"], y=df["ventas"],
        fill="tozeroy",
        fillcolor="rgba(79,110,247,0.08)",
        line=dict(color=C_PRIMARY, width=2.5),
        name="Ventas reales",
        hovertemplate="%{x|%b %Y}: <b>%{y:,.0f} €</b><extra></extra>",
    ))

    # Punto de predicción
    fig.add_trace(go.Scatter(
        x=[next_date], y=[prediccion],
        mode="markers",
        marker=dict(color=C_WARNING, size=14, symbol="diamond",
                    line=dict(color="white", width=2)),
        name="Predicción",
        hovertemplate=f"Predicción {pd.Timestamp(next_date).strftime('%b %Y')}: "
                      f"<b>{prediccion:,.0f} €</b><extra></extra>",
    ))

    # Banda de confianza 80%
    fig.add_trace(go.Scatter(
        x=[next_date, next_date],
        y=[prediccion - ci, prediccion + ci],
        mode="lines",
        line=dict(color=C_WARNING, width=0),
        showlegend=False,
    ))
    fig.add_shape(
        type="rect",
        x0=pd.Timestamp(next_date) - pd.Timedelta(days=12),
        x1=pd.Timestamp(next_date) + pd.Timedelta(days=12),
        y0=max(0, prediccion - ci),
        y1=prediccion + ci,
        fillcolor="rgba(245,158,11,0.15)",
        line=dict(color=C_WARNING, width=1, dash="dot"),
    )

    # Línea vertical separadora
    fig.add_vline(
        x=pd.Timestamp(next_date).timestamp() * 1000,
        line_dash="dash",
        line_color=C_GRAY,
        line_width=1,
        annotation_text="→ predicción",
        annotation_position="top right",
    )

    fig.update_layout(
        **LAYOUT_BASE,
        title="Histórico de ventas y predicción",
        yaxis_tickformat=",.0f",
        yaxis_ticksuffix=" €",
        height=380,
    )
    return fig


def fig_error_evolucion(pred_df: pd.DataFrame) -> go.Figure:
    """
    Evolución del error de predicción mes a mes.
    """
    df = pred_df.dropna(subset=["real", "error_pct"]).copy()
    if df.empty:
        return _empty_fig("Sin datos de error aún. Introduce la primera venta real.")

    fig = make_subplots(specs=[[{"secondary_y": True}]])

    # Barras de error absoluto
    colors = [C_SECONDARY if e <= 10 else C_WARNING if e <= 20 else C_DANGER
              for e in df["error_pct"]]
    fig.add_trace(go.Bar(
        x=df["fecha"], y=df["error_pct"],
        name="Error (%)",
        marker_color=colors,
        opacity=0.85,
        hovertemplate="%{x|%b %Y}: <b>%{y:.1f}%</b><extra></extra>",
    ), secondary_y=False)

    # Línea de predicción vs real
    fig.add_trace(go.Scatter(
        x=df["fecha"], y=df["prediccion"],
        mode="lines+markers",
        name="Predicho",
        line=dict(color=C_WARNING, width=2, dash="dot"),
        marker=dict(size=7),
        hovertemplate="%{x|%b %Y}: %{y:,.0f} €<extra></extra>",
    ), secondary_y=True)
    fig.add_trace(go.Scatter(
        x=df["fecha"], y=df["real"],
        mode="lines+markers",
        name="Real",
        line=dict(color=C_PRIMARY, width=2),
        marker=dict(size=7),
        hovertemplate="%{x|%b %Y}: %{y:,.0f} €<extra></extra>",
    ), secondary_y=True)

    # Línea objetivo de error
    fig.add_hline(y=10, line_dash="dash", line_color=C_SECONDARY,
                  line_width=1, annotation_text="objetivo 10%",
                  annotation_font_color=C_SECONDARY)

    fig.update_layout(
        **LAYOUT_BASE,
        title="Evolución del error de predicción",
        height=360,
    )
    fig.update_yaxes(title_text="Error (%)", ticksuffix="%", secondary_y=False)
    fig.update_yaxes(title_text="Ventas (€)", tickformat=",.0f",
                     ticksuffix=" €", secondary_y=True)
    return fig


def fig_feature_importance(importance: dict, top_n: int = 12) -> go.Figure:
    """
    Gráfico horizontal de importancia de variables.
    """
    items = sorted(importance.items(), key=lambda x: x[1])[-top_n:]
    features, values = zip(*items)

    # Mapeo de nombres técnicos → legibles
    rename = {
        "ventas_lag1": "Venta mes anterior",
        "ventas_lag2": "Venta hace 2 meses",
        "ventas_lag3": "Venta hace 3 meses",
        "ventas_lag6": "Venta hace 6 meses",
        "ventas_lag12": "Venta mismo mes año ant.",
        "media_3m":  "Media móvil 3m",
        "media_6m":  "Media móvil 6m",
        "media_12m": "Media móvil 12m",
        "std_3m":    "Volatilidad 3m",
        "std_6m":    "Volatilidad 6m",
        "mes":       "Mes del año",
        "mes_sin":   "Estacionalidad (seno)",
        "mes_cos":   "Estacionalidad (coseno)",
        "tendencia": "Tendencia temporal",
        "es_navidad": "Temporada navideña",
        "es_verano":  "Temporada verano",
        "festivos_mes": "Festivos en el mes",
        "pct_cambio_1m":  "Cambio % 1m",
        "pct_cambio_3m":  "Cambio % 3m",
        "pct_cambio_12m": "Cambio % 12m",
    }
    labels = [rename.get(f, f) for f in features]

    bar_colors = [
        C_PRIMARY if v == max(values)
        else f"rgba(79,110,247,{0.4 + 0.6 * v / max(values):.2f})"
        for v in values
    ]

    fig = go.Figure(go.Bar(
        x=list(values), y=labels,
        orientation="h",
        marker_color=bar_colors,
        hovertemplate="%{y}: <b>%{x:.4f}</b><extra></extra>",
    ))
    fig.update_layout(
        **LAYOUT_BASE,
        title="Importancia de variables",
        xaxis_title="Importancia relativa",
        height=max(300, len(items) * 30 + 80),
    )
    return fig


def fig_prediccion_vs_real(df_hist: pd.DataFrame, pred_df: pd.DataFrame) -> go.Figure:
    """
    Scatter de predicción vs valor real para evaluar sesgo del modelo.
    """
    df = pred_df.dropna(subset=["real"]).copy()
    if df.empty:
        return _empty_fig("Sin comparativas aún. Introduce al menos una venta real.")

    max_val = max(df["real"].max(), df["prediccion"].max()) * 1.05
    fig = go.Figure()

    # Línea perfecta
    fig.add_trace(go.Scatter(
        x=[0, max_val], y=[0, max_val],
        mode="lines",
        line=dict(color=C_GRAY, dash="dash", width=1),
        name="Predicción perfecta",
        hoverinfo="skip",
    ))

    fig.add_trace(go.Scatter(
        x=df["real"], y=df["prediccion"],
        mode="markers+text",
        text=df["fecha"].dt.strftime("%b %y"),
        textposition="top center",
        textfont=dict(size=10),
        marker=dict(
            size=12, color=df["error_pct"],
            colorscale=[[0, C_SECONDARY], [0.5, C_WARNING], [1, C_DANGER]],
            colorbar=dict(title="Error (%)"),
            showscale=True,
        ),
        name="Meses",
        hovertemplate="Real: <b>%{x:,.0f} €</b><br>Predicho: <b>%{y:,.0f} €</b><extra></extra>",
    ))

    fig.update_layout(
        **LAYOUT_BASE,
        title="Predicción vs Valor real",
        xaxis_title="Ventas reales (€)",
        yaxis_title="Ventas predichas (€)",
        xaxis_tickformat=",.0f",
        yaxis_tickformat=",.0f",
        height=380,
    )
    return fig


def fig_gauge_accuracy(mape: float) -> go.Figure:
    """Gauge circular mostrando precisión del modelo (100% - MAPE)."""
    accuracy = max(0, min(100, 100 - mape))
    color = C_SECONDARY if accuracy >= 85 else C_WARNING if accuracy >= 70 else C_DANGER

    fig = go.Figure(go.Indicator(
        mode="gauge+number+delta",
        value=accuracy,
        title={"text": "Precisión del modelo", "font": {"size": 14}},
        number={"suffix": "%", "font": {"size": 28, "color": color}},
        gauge={
            "axis": {"range": [0, 100], "tickwidth": 1},
            "bar": {"color": color, "thickness": 0.25},
            "bgcolor": "rgba(148,163,184,0.1)",
            "steps": [
                {"range": [0, 70],  "color": "rgba(239,68,68,0.1)"},
                {"range": [70, 85], "color": "rgba(245,158,11,0.1)"},
                {"range": [85, 100],"color": "rgba(16,185,129,0.1)"},
            ],
            "threshold": {
                "line": {"color": color, "width": 3},
                "thickness": 0.75,
                "value": accuracy,
            },
        },
    ))
    fig.update_layout(paper_bgcolor=C_BG, font_family=FONT_FAMILY,
                      margin=dict(l=20, r=20, t=40, b=20), height=220)
    return fig


def _empty_fig(message: str) -> go.Figure:
    fig = go.Figure()
    fig.add_annotation(
        text=message, xref="paper", yref="paper",
        x=0.5, y=0.5, showarrow=False,
        font=dict(size=14, color=C_GRAY),
    )
    fig.update_layout(**LAYOUT_BASE, height=260)
    return fig


def fig_prediccion_agentes(pred_df: pd.DataFrame) -> go.Figure:
    """
    Gráfico de barras horizontal con la predicción de cada agente para el
    próximo mes, ordenado de mayor a menor. Color según variación respecto
    al mes anterior.
    """
    if pred_df.empty:
        return _empty_fig("Sin predicciones de agentes disponibles.")

    df = pred_df.sort_values("prediccion", ascending=True).copy()

    colors = [
        C_SECONDARY if v >= 0 else C_DANGER
        for v in df["variacion_pct"]
    ]

    fig = go.Figure(go.Bar(
        x=df["prediccion"],
        y=df["agente"],
        orientation="h",
        marker_color=colors,
        opacity=0.85,
        customdata=df[["ultimo_real","variacion_pct","zona"]].values,
        hovertemplate=(
            "<b>%{y}</b><br>"
            "Predicción: <b>%{x:,.0f} €</b><br>"
            "Mes anterior: %{customdata[0]:,.0f} €<br>"
            "Variación: %{customdata[1]:+.1f}%<br>"
            "Zona: %{customdata[2]}<extra></extra>"
        ),
    ))

    fig.update_layout(
        **LAYOUT_BASE,
        title="Predicción por agente — próximo mes",
        xaxis_title="Primas predichas (€)",
        xaxis_tickformat=",.0f",
        xaxis_ticksuffix=" €",
        height=max(320, len(df) * 36 + 80),
    )
    return fig


def fig_agentes_variacion(pred_df: pd.DataFrame) -> go.Figure:
    """
    Gráfico de barras mostrando la variación % respecto al mes anterior,
    con barras verdes/rojas.
    """
    if pred_df.empty:
        return _empty_fig("Sin datos de variación disponibles.")

    df = pred_df.sort_values("variacion_pct", ascending=True).copy()

    colors = [C_SECONDARY if v >= 0 else C_DANGER for v in df["variacion_pct"]]

    fig = go.Figure(go.Bar(
        x=df["variacion_pct"],
        y=df["agente"],
        orientation="h",
        marker_color=colors,
        opacity=0.85,
        hovertemplate="<b>%{y}</b>: <b>%{x:+.1f}%</b><extra></extra>",
    ))

    fig.add_vline(x=0, line_color=C_GRAY, line_width=1)

    fig.update_layout(
        **LAYOUT_BASE,
        title="Variación vs mes anterior (%)",
        xaxis_title="Variación (%)",
        xaxis_ticksuffix="%",
        height=max(320, len(df) * 36 + 80),
    )
    return fig
