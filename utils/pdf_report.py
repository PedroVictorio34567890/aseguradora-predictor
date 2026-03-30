"""
Generador de informe PDF mensual para el Predictor de Ventas.
Usa reportlab. No toca ninguna lógica del modelo.
"""

import io
import pandas as pd
import numpy as np
from datetime import datetime

from reportlab.lib.pagesizes import A4
from reportlab.lib.units import cm
from reportlab.lib import colors
from reportlab.lib.styles import ParagraphStyle
from reportlab.platypus import (
    SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle,
    HRFlowable, KeepTogether, PageBreak,
)
from reportlab.lib.enums import TA_LEFT, TA_CENTER, TA_RIGHT

# ── Paleta ───────────────────────────────────────────────────────────────────
C_NAVY   = colors.HexColor("#1c3f6e")
C_BLUE   = colors.HexColor("#2d5ba3")
C_LIGHT  = colors.HexColor("#eef3fa")
C_BORDER = colors.HexColor("#dcdad4")
C_TEXT   = colors.HexColor("#18181b")
C_MUTED  = colors.HexColor("#6b6860")
C_OK     = colors.HexColor("#166534")
C_OK_BG  = colors.HexColor("#edf7f1")
C_WARN   = colors.HexColor("#7c4a00")
C_WARN_BG= colors.HexColor("#fdf5e6")
C_ERR    = colors.HexColor("#7c1d1d")
C_ERR_BG = colors.HexColor("#fdf0f0")
C_WHITE  = colors.white
C_GREEN  = colors.HexColor("#166534")
C_RED    = colors.HexColor("#7c1d1d")
C_GRAY   = colors.HexColor("#dcdad4")

MESES_ES = {
    "January":"Enero","February":"Febrero","March":"Marzo",
    "April":"Abril","May":"Mayo","June":"Junio",
    "July":"Julio","August":"Agosto","September":"Septiembre",
    "October":"Octubre","November":"Noviembre","December":"Diciembre",
}

def mes_es(ts):
    t = pd.Timestamp(ts)
    return f"{MESES_ES.get(t.strftime('%B'), t.strftime('%B'))} {t.year}"

# ── Estilos ───────────────────────────────────────────────────────────────────
def _styles():
    base = "Helvetica"
    bold = "Helvetica-Bold"
    return {
        "title": ParagraphStyle("title", fontName=bold, fontSize=20, textColor=C_NAVY,
                                leading=24, spaceAfter=4),
        "subtitle": ParagraphStyle("subtitle", fontName=base, fontSize=10, textColor=C_MUTED,
                                   leading=14, spaceAfter=16),
        "section": ParagraphStyle("section", fontName=bold, fontSize=8, textColor=C_MUTED,
                                  leading=10, spaceBefore=20, spaceAfter=8,
                                  textTransform="uppercase", letterSpacing=1.2),
        "body": ParagraphStyle("body", fontName=base, fontSize=9.5, textColor=C_TEXT,
                               leading=14, spaceAfter=6),
        "small": ParagraphStyle("small", fontName=base, fontSize=8, textColor=C_MUTED,
                                leading=11, spaceAfter=4),
        "pred_label": ParagraphStyle("pred_label", fontName=bold, fontSize=8, textColor=C_MUTED,
                                     leading=10, alignment=TA_CENTER, textTransform="uppercase",
                                     letterSpacing=1.2),
        "pred_amount": ParagraphStyle("pred_amount", fontName=bold, fontSize=28, textColor=C_NAVY,
                                      leading=32, alignment=TA_CENTER),
        "pred_ci": ParagraphStyle("pred_ci", fontName="Helvetica-Oblique", fontSize=8,
                                  textColor=C_MUTED, leading=11, alignment=TA_CENTER),
        "metric_label": ParagraphStyle("metric_label", fontName=bold, fontSize=7.5,
                                       textColor=C_MUTED, leading=10, alignment=TA_CENTER,
                                       textTransform="uppercase", letterSpacing=1),
        "metric_value": ParagraphStyle("metric_value", fontName=bold, fontSize=16,
                                       textColor=C_TEXT, leading=20, alignment=TA_CENTER),
        "metric_sub": ParagraphStyle("metric_sub", fontName=base, fontSize=7.5,
                                     textColor=C_MUTED, leading=10, alignment=TA_CENTER),
        "footer": ParagraphStyle("footer", fontName=base, fontSize=7.5, textColor=C_MUTED,
                                 leading=10, alignment=TA_CENTER),
        "th": ParagraphStyle("th", fontName=bold, fontSize=8, textColor=C_WHITE,
                              leading=11, alignment=TA_CENTER),
        "td": ParagraphStyle("td", fontName=base, fontSize=8.5, textColor=C_TEXT,
                             leading=12, alignment=TA_CENTER),
        "td_left": ParagraphStyle("td_left", fontName=base, fontSize=8.5, textColor=C_TEXT,
                                  leading=12, alignment=TA_LEFT),
    }

# ── Helpers ───────────────────────────────────────────────────────────────────
def _hr():
    return HRFlowable(width="100%", thickness=0.5, color=C_BORDER, spaceAfter=0, spaceBefore=0)

def _spacer(h=0.3):
    return Spacer(1, h * cm)

def _metric_cell(label, value, sub="", ok=None):
    s = _styles()
    color = C_OK if ok == "ok" else C_WARN if ok == "warn" else C_ERR if ok == "err" else C_TEXT
    val_style = ParagraphStyle(
        "mv", fontName="Helvetica-Bold", fontSize=14, textColor=color,
        leading=17, alignment=TA_CENTER, splitLongWords=False,
    )
    valor_sin_cortes   = str(value).replace(" ", "&nbsp;")
    etiqueta_sin_cortes = str(label).replace(" ", "&nbsp;")
    content = [
        Paragraph(f"<nobr>{etiqueta_sin_cortes}</nobr>", s["metric_label"]),
        Paragraph(f"<nobr>{valor_sin_cortes}</nobr>", val_style),
    ]
    if sub:
        sub_sin_cortes = str(sub).replace(" ", "&nbsp;")
        content.append(Paragraph(f"<nobr>{sub_sin_cortes}</nobr>", s["metric_sub"]))
    t = Table([content], colWidths=["100%"])
    t.setStyle(TableStyle([
        ("BACKGROUND",    (0,0), (-1,-1), C_LIGHT),
        ("BOX",           (0,0), (-1,-1), 0.5, C_BORDER),
        ("ROUNDEDCORNERS",[6]),
        ("TOPPADDING",    (0,0), (-1,-1), 10),
        ("BOTTOMPADDING", (0,0), (-1,-1), 10),
        ("LEFTPADDING",   (0,0), (-1,-1), 6),
        ("RIGHTPADDING",  (0,0), (-1,-1), 6),
    ]))
    return t

# ── Función principal ─────────────────────────────────────────────────────────
def generar_informe_pdf(
    prediccion: float,
    ci: float,
    next_date,
    df_historico: pd.DataFrame,
    meta: dict,
    pred_df=None,
    nombre_empresa: str = "",
    pred_agentes_df: pd.DataFrame = None,
) -> bytes:
    """
    Genera el informe mensual en PDF y devuelve los bytes.
    pred_agentes_df: DataFrame con columnas agente, zona, prediccion,
                     ultimo_real, variacion_pct (opcional).
    """
    buffer = io.BytesIO()
    doc = SimpleDocTemplate(
        buffer,
        pagesize=A4,
        leftMargin=2*cm, rightMargin=2*cm,
        topMargin=2*cm, bottomMargin=2*cm,
        title=f"Informe Predicción {mes_es(next_date)}",
        author="Predictor de Ventas",
    )

    s = _styles()
    W = A4[0] - 4*cm
    story = []

    # ── CABECERA ──────────────────────────────────────────────────────────────
    fecha_gen = datetime.now().strftime("%d/%m/%Y")
    header_data = [[
        Paragraph("Predictor de Ventas", s["title"]),
        Paragraph(f"Generado el {fecha_gen}", s["small"]),
    ]]
    header_t = Table(header_data, colWidths=[W*0.7, W*0.3])
    header_t.setStyle(TableStyle([
        ("VALIGN",       (0,0), (-1,-1), "BOTTOM"),
        ("ALIGN",        (1,0), (1,0),   "RIGHT"),
        ("LEFTPADDING",  (0,0), (-1,-1), 0),
        ("RIGHTPADDING", (0,0), (-1,-1), 0),
        ("BOTTOMPADDING",(0,0), (-1,-1), 0),
        ("TOPPADDING",   (0,0), (-1,-1), 0),
    ]))
    story.append(header_t)

    subtitulo = nombre_empresa if nombre_empresa else "Informe mensual de predicción de ventas"
    story.append(Paragraph(subtitulo, s["subtitle"]))
    story.append(_hr())
    story.append(_spacer(0.4))

    # ── HERO PREDICCIÓN TOTAL ─────────────────────────────────────────────────
    mes_str = mes_es(next_date)
    pred_block = [
        [Paragraph(f"Predicción total para {mes_str}", s["pred_label"])],
        [Paragraph(f"{prediccion:,.0f} €", s["pred_amount"])],
        [Paragraph(
            f"Intervalo de confianza 80%:  {max(0, prediccion-ci):,.0f} €  —  {prediccion+ci:,.0f} €",
            s["pred_ci"]
        )],
    ]
    pred_t = Table(pred_block, colWidths=[W])
    pred_t.setStyle(TableStyle([
        ("BACKGROUND",    (0,0), (-1,-1), C_LIGHT),
        ("BOX",           (0,0), (-1,-1), 0.5, C_NAVY),
        ("LINEABOVE",     (0,0), (-1,0),  3,   C_NAVY),
        ("ROUNDEDCORNERS",[6]),
        ("TOPPADDING",    (0,0), (-1,-1), 14),
        ("BOTTOMPADDING", (0,2), (-1,-1), 14),
        ("LEFTPADDING",   (0,0), (-1,-1), 16),
        ("RIGHTPADDING",  (0,0), (-1,-1), 16),
        ("ROWBACKGROUNDS",(0,0), (-1,-1), [C_LIGHT]),
    ]))
    story.append(pred_t)
    story.append(_spacer(0.5))

    # ── MÉTRICAS DEL MODELO ───────────────────────────────────────────────────
    story.append(Paragraph("Estado del modelo", s["section"]))
    if meta:
        m       = meta.get("metrics", {})
        mape    = m.get("mape", 0)
        mae     = m.get("mae",  0)
        r2      = m.get("r2",   0)
        n_ret   = meta.get("n_retrain", 1)
        ok_mape = "ok" if mape <= 10 else "warn" if mape <= 20 else "err"
        metrics_column = [
            _metric_cell("Precisión",          f"{max(0,100-mape):.1f}%", "100% - MAPE", ok=ok_mape),
            _metric_cell("Error medio (MAE)",   f"{mae:,.0f} €",          "por mes"),
            _metric_cell("R²",                  f"{r2:.3f}",              "varianza explicada"),
            _metric_cell("Reentrenamientos",    str(n_ret),               "ciclos completados"),
        ]
        mt = Table([[c] for c in metrics_column], colWidths=[W], hAlign="LEFT")
        mt.setStyle(TableStyle([
            ("LEFTPADDING",   (0,0), (-1,-1), 0),
            ("RIGHTPADDING",  (0,0), (-1,-1), 0),
            ("TOPPADDING",    (0,0), (-1,-1), 0),
            ("BOTTOMPADDING", (0,0), (-1,-1), 8),
        ]))
        story.append(mt)
    story.append(_spacer(0.5))

    # ── HISTÓRICO RECIENTE ────────────────────────────────────────────────────
    story.append(Paragraph("Histórico reciente de ventas", s["section"]))
    if df_historico is not None and len(df_historico) > 0:
        df_show     = df_historico.tail(12).copy()
        df_show     = df_show.sort_values("fecha", ascending=False)
        th          = [Paragraph(h, s["th"]) for h in ["Mes", "Ventas", "Var. mes ant."]]
        rows        = [th]
        ventas_list = df_show["ventas"].tolist()
        fechas_list = df_show["fecha"].tolist()
        for i, (fecha, venta) in enumerate(zip(fechas_list, ventas_list)):
            if i < len(ventas_list) - 1:
                prev    = ventas_list[i+1]
                var     = (venta - prev) / prev * 100 if prev else 0
                var_str = f"+{var:.1f}%" if var >= 0 else f"{var:.1f}%"
                var_color = C_OK if var >= 0 else C_ERR
            else:
                var_str   = "—"
                var_color = C_MUTED
            var_p = ParagraphStyle("var", fontName="Helvetica-Bold", fontSize=8.5,
                                   textColor=var_color, leading=12, alignment=TA_CENTER)
            rows.append([
                Paragraph(mes_es(fecha), s["td_left"]),
                Paragraph(f"{venta:,.0f} €", s["td"]),
                Paragraph(var_str, var_p),
            ])
        col_w  = [W*0.45, W*0.3, W*0.25]
        hist_t = Table(rows, colWidths=col_w, hAlign="LEFT")
        hist_t.setStyle(TableStyle([
            ("BACKGROUND",    (0,0), (-1,0),  C_NAVY),
            ("ROWBACKGROUNDS",(0,1), (-1,-1), [C_WHITE, C_LIGHT]),
            ("BOX",           (0,0), (-1,-1), 0.5, C_BORDER),
            ("LINEBELOW",     (0,0), (-1,-2), 0.3, C_BORDER),
            ("TOPPADDING",    (0,0), (-1,-1), 6),
            ("BOTTOMPADDING", (0,0), (-1,-1), 6),
            ("LEFTPADDING",   (0,0), (-1,-1), 10),
            ("RIGHTPADDING",  (0,0), (-1,-1), 10),
        ]))
        story.append(hist_t)
    story.append(_spacer(0.5))

    # ── DESGLOSE POR AGENTE ───────────────────────────────────────────────────
    if pred_agentes_df is not None and not pred_agentes_df.empty:
        story.append(PageBreak())
        story.append(Paragraph(f"Desglose por agente — {mes_str}", s["section"]))

        # Métricas resumen de agentes
        total_ag   = pred_agentes_df["prediccion"].sum()
        n_subida   = (pred_agentes_df["variacion_pct"] >= 0).sum()
        n_bajada   = (pred_agentes_df["variacion_pct"] < 0).sum()
        top_agente = pred_agentes_df.iloc[0]["agente"] if not pred_agentes_df.empty else "—"
        top_pred   = pred_agentes_df.iloc[0]["prediccion"] if not pred_agentes_df.empty else 0

        resumen_ag = [
            _metric_cell("Total agentes",   f"{total_ag:,.0f} €",  "suma predicciones"),
            _metric_cell("Mejor agente",     str(top_agente),       f"{top_pred:,.0f} €"),
            _metric_cell("Agentes al alza",  str(int(n_subida)),    "vs mes anterior"),
            _metric_cell("Agentes a la baja",str(int(n_bajada)),    "vs mes anterior"),
        ]
        ra_t = Table([[c] for c in resumen_ag], colWidths=[W], hAlign="LEFT")
        ra_t.setStyle(TableStyle([
            ("LEFTPADDING",   (0,0), (-1,-1), 0),
            ("RIGHTPADDING",  (0,0), (-1,-1), 0),
            ("TOPPADDING",    (0,0), (-1,-1), 0),
            ("BOTTOMPADDING", (0,0), (-1,-1), 8),
        ]))
        story.append(ra_t)
        story.append(_spacer(0.4))

        # Tabla detalle por agente
        tiene_zona = "zona" in pred_agentes_df.columns and pred_agentes_df["zona"].notna().any()

        if tiene_zona:
            headers  = ["Agente", "Zona", "Mes anterior", "Predicción", "Variación"]
            col_ws   = [W*0.28, W*0.16, W*0.18, W*0.18, W*0.20]
        else:
            headers  = ["Agente", "Mes anterior", "Predicción", "Variación"]
            col_ws   = [W*0.34, W*0.22, W*0.22, W*0.22]

        th_ag = [Paragraph(h, s["th"]) for h in headers]
        rows_ag = [th_ag]

        df_sorted = pred_agentes_df.sort_values("prediccion", ascending=False)
        for _, row in df_sorted.iterrows():
            var     = row["variacion_pct"]
            var_str = f"+{var:.1f}%" if var >= 0 else f"{var:.1f}%"
            var_color = C_GREEN if var >= 0 else C_RED
            var_style = ParagraphStyle("vs", fontName="Helvetica-Bold", fontSize=8.5,
                                       textColor=var_color, leading=12, alignment=TA_CENTER)
            if tiene_zona:
                rows_ag.append([
                    Paragraph(str(row["agente"]),              s["td_left"]),
                    Paragraph(str(row.get("zona","—")),        s["td"]),
                    Paragraph(f"{row['ultimo_real']:,.0f} €",  s["td"]),
                    Paragraph(f"{row['prediccion']:,.0f} €",   s["td"]),
                    Paragraph(var_str,                          var_style),
                ])
            else:
                rows_ag.append([
                    Paragraph(str(row["agente"]),              s["td_left"]),
                    Paragraph(f"{row['ultimo_real']:,.0f} €",  s["td"]),
                    Paragraph(f"{row['prediccion']:,.0f} €",   s["td"]),
                    Paragraph(var_str,                          var_style),
                ])

        ag_t = Table(rows_ag, colWidths=col_ws, hAlign="LEFT")
        ag_t.setStyle(TableStyle([
            ("BACKGROUND",    (0,0), (-1,0),  C_NAVY),
            ("ROWBACKGROUNDS",(0,1), (-1,-1), [C_WHITE, C_LIGHT]),
            ("BOX",           (0,0), (-1,-1), 0.5, C_BORDER),
            ("LINEBELOW",     (0,0), (-1,-2), 0.3, C_BORDER),
            ("TOPPADDING",    (0,0), (-1,-1), 6),
            ("BOTTOMPADDING", (0,0), (-1,-1), 6),
            ("LEFTPADDING",   (0,0), (-1,-1), 10),
            ("RIGHTPADDING",  (0,0), (-1,-1), 10),
        ]))
        story.append(ag_t)
        story.append(_spacer(0.3))
        story.append(Paragraph(
            "Las predicciones por agente se calculan con modelos individuales "
            "entrenados sobre el histórico de cada agente.",
            s["body"],
        ))

    # ── HISTORIAL DE PREDICCIONES CONFIRMADAS ─────────────────────────────────
    if pred_df is not None:
        confirmed = pred_df.dropna(subset=["real"])
        if not confirmed.empty:
            story.append(_spacer(0.5))
            story.append(Paragraph("Historial de predicciones confirmadas", s["section"]))
            th2   = [Paragraph(h, s["th"]) for h in ["Mes","Predicción","Real","Error abs.","Error %"]]
            rows2 = [th2]
            for _, row in confirmed.sort_values("fecha", ascending=False).iterrows():
                ep       = row["error_pct"]
                ep_color = C_OK if ep <= 10 else C_WARN if ep <= 20 else C_ERR
                ep_style = ParagraphStyle("ep", fontName="Helvetica-Bold", fontSize=8.5,
                                          textColor=ep_color, leading=12, alignment=TA_CENTER)
                rows2.append([
                    Paragraph(mes_es(row["fecha"]),             s["td_left"]),
                    Paragraph(f"{row['prediccion']:,.0f} €",    s["td"]),
                    Paragraph(f"{row['real']:,.0f} €",          s["td"]),
                    Paragraph(f"{row['error_absoluto']:,.0f} €",s["td"]),
                    Paragraph(f"{ep:.1f}%",                     ep_style),
                ])
            col_w2  = [W*0.25, W*0.2, W*0.2, W*0.2, W*0.15]
            pred_t2 = Table(rows2, colWidths=col_w2, hAlign="LEFT")
            pred_t2.setStyle(TableStyle([
                ("BACKGROUND",    (0,0), (-1,0),  C_NAVY),
                ("ROWBACKGROUNDS",(0,1), (-1,-1), [C_WHITE, C_LIGHT]),
                ("BOX",           (0,0), (-1,-1), 0.5, C_BORDER),
                ("LINEBELOW",     (0,0), (-1,-2), 0.3, C_BORDER),
                ("TOPPADDING",    (0,0), (-1,-1), 6),
                ("BOTTOMPADDING", (0,0), (-1,-1), 6),
                ("LEFTPADDING",   (0,0), (-1,-1), 10),
                ("RIGHTPADDING",  (0,0), (-1,-1), 10),
            ]))
            story.append(pred_t2)
            story.append(_spacer(0.3))
            mean_e = confirmed["error_pct"].mean()
            label  = "Excelente" if mean_e <= 10 else "Mejorable" if mean_e <= 20 else "Alto"
            story.append(Paragraph(
                f"Error medio acumulado: <b>{mean_e:.1f}%</b> — {label}",
                s["body"],
            ))

    # ── PIE ───────────────────────────────────────────────────────────────────
    story.append(_spacer(0.8))
    story.append(_hr())
    story.append(_spacer(0.2))
    story.append(Paragraph(
        f"Informe generado automáticamente por Predictor de Ventas · {fecha_gen}",
        s["footer"],
    ))

    doc.build(story)
    buffer.seek(0)
    return buffer.read()
