"""
Pipeline de preprocesado y feature engineering para predicción de ventas.
Gestiona la carga, limpieza, transformación y acumulación de datos históricos.
"""

import pandas as pd
import numpy as np
from pathlib import Path
import json
from datetime import datetime, date
import warnings
warnings.filterwarnings("ignore")

DATA_DIR = Path("data")
HISTORIC_FILE = DATA_DIR / "historico.csv"
PREDICTIONS_FILE = DATA_DIR / "predicciones.csv"
CONFIG_FILE = DATA_DIR / "config.json"

SPANISH_HOLIDAYS = [
    "01-01", "01-06", "05-01", "08-15",
    "10-12", "11-01", "12-06", "12-08", "12-25",
]

def ensure_data_dir():
    DATA_DIR.mkdir(exist_ok=True)

def load_config():
    if CONFIG_FILE.exists():
        with open(CONFIG_FILE) as f:
            return json.load(f)
    return {}

def save_config(config: dict):
    ensure_data_dir()
    with open(CONFIG_FILE, "w") as f:
        json.dump(config, f, indent=2, default=str)

def validate_uploaded_csv(df: pd.DataFrame) -> tuple[bool, str]:
    """
    Valida que el CSV subido tenga las columnas mínimas necesarias.
    Devuelve (ok: bool, mensaje: str).
    """
    required = ["fecha", "ventas"]
    missing = [c for c in required if c not in df.columns]
    if missing:
        return False, f"Faltan columnas obligatorias: {missing}. El CSV debe tener al menos 'fecha' y 'ventas'."
    
    try:
        df["fecha"] = pd.to_datetime(df["fecha"])
    except Exception:
        return False, "La columna 'fecha' no tiene un formato de fecha válido (usa YYYY-MM o YYYY-MM-DD)."
    
    if df["ventas"].isnull().all():
        return False, "La columna 'ventas' está vacía."
    
    if len(df) < 12:
        return False, f"Se necesitan al menos 12 meses de datos históricos. Tienes {len(df)}."
    
    return True, "OK"

def load_and_merge_csvs(
    ventas_df: pd.DataFrame,
    hospitales_df: pd.DataFrame | None = None,
    competidores_df: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """
    Combina los DataFrames de entrada en uno unificado y mensual.
    """
    df = ventas_df.copy()
    df["fecha"] = pd.to_datetime(df["fecha"])
    
    # Normalizar a primer día del mes
    df["fecha"] = df["fecha"].dt.to_period("M").dt.to_timestamp()
    df = df.groupby("fecha", as_index=False).agg({"ventas": "sum"})
    
    # Merge con hospitales/agentes si existe
    # Solo se agregan columnas numéricas (agrupadas por fecha)
    if hospitales_df is not None and not hospitales_df.empty:
        hosp = hospitales_df.copy()
        hosp["fecha"] = pd.to_datetime(hosp["fecha"]).dt.to_period("M").dt.to_timestamp()
        # Seleccionar solo columnas numéricas + fecha para el merge global
        num_cols = ["fecha"] + [
            c for c in hosp.columns
            if c != "fecha" and hosp[c].dtype in ["int64","float64","int32","float32"]
        ]
        hosp_agg = hosp[num_cols].groupby("fecha", as_index=False).sum()
        df = df.merge(hosp_agg, on="fecha", how="left")

    # Merge con competidores si existe
    if competidores_df is not None and not competidores_df.empty:
        comp = competidores_df.copy()
        comp["fecha"] = pd.to_datetime(comp["fecha"]).dt.to_period("M").dt.to_timestamp()
        num_cols_c = ["fecha"] + [
            c for c in comp.columns
            if c != "fecha" and comp[c].dtype in ["int64","float64","int32","float32"]
        ]
        comp_agg = comp[num_cols_c].groupby("fecha", as_index=False).mean()
        df = df.merge(comp_agg, on="fecha", how="left")
    
    df = df.sort_values("fecha").reset_index(drop=True)
    return df

def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Genera todas las features de tiempo, estacionalidad, lags y tendencia.
    """
    df = df.copy()
    df["fecha"] = pd.to_datetime(df["fecha"])
    df = df.sort_values("fecha").reset_index(drop=True)
    
    # ── Temporales básicas ──────────────────────────────────────────────────
    df["mes"]        = df["fecha"].dt.month
    df["trimestre"]  = df["fecha"].dt.quarter
    df["anio"]       = df["fecha"].dt.year
    
    # ── Estacionalidad trigonométrica (captura periodicidad anual) ──────────
    df["mes_sin"] = np.sin(2 * np.pi * df["mes"] / 12)
    df["mes_cos"] = np.cos(2 * np.pi * df["mes"] / 12)
    df["trim_sin"] = np.sin(2 * np.pi * df["trimestre"] / 4)
    df["trim_cos"] = np.cos(2 * np.pi * df["trimestre"] / 4)
    
    # ── Festivos españoles en el mes ────────────────────────────────────────
    def count_holidays(row):
        mes_str = row["fecha"].strftime("%m")
        return sum(1 for h in SPANISH_HOLIDAYS if h.startswith(mes_str))
    df["festivos_mes"] = df.apply(count_holidays, axis=1)
    
    # ── Flags de temporada alta ─────────────────────────────────────────────
    df["es_navidad"]  = df["mes"].isin([11, 12]).astype(int)
    df["es_verano"]   = df["mes"].isin([6, 7, 8]).astype(int)
    df["es_q1"]       = (df["mes"] == 1).astype(int)  # arranque de año (bajada típica)
    
    # ── Lags (meses anteriores) ─────────────────────────────────────────────
    for lag in [1, 2, 3, 6, 12]:
        df[f"ventas_lag{lag}"] = df["ventas"].shift(lag)
    
    # ── Medias móviles ──────────────────────────────────────────────────────
    df["media_3m"]  = df["ventas"].shift(1).rolling(3).mean()
    df["media_6m"]  = df["ventas"].shift(1).rolling(6).mean()
    df["media_12m"] = df["ventas"].shift(1).rolling(12).mean()
    
    # ── Desviación estándar (volatilidad reciente) ──────────────────────────
    df["std_3m"]  = df["ventas"].shift(1).rolling(3).std()
    df["std_6m"]  = df["ventas"].shift(1).rolling(6).std()
    
    # ── Tendencia: incremento respecto al mes anterior ──────────────────────
    df["pct_cambio_1m"]  = df["ventas"].shift(1).pct_change(1)
    df["pct_cambio_3m"]  = df["ventas"].shift(1).pct_change(3)
    df["pct_cambio_12m"] = df["ventas"].shift(1).pct_change(12)
    
    # ── Tendencia lineal numérica ───────────────────────────────────────────
    df["tendencia"] = np.arange(len(df))
    
    return df

def get_feature_columns(df: pd.DataFrame) -> list[str]:
    """
    Devuelve la lista de columnas numéricas a usar como features.
    Excluye target, fecha y cualquier columna de texto.
    """
    exclude = {"fecha", "ventas"}
    return [
        c for c in df.columns
        if c not in exclude and df[c].dtype in ["int64","float64","int32","float32"]
    ]

def prepare_train_data(df: pd.DataFrame, min_rows: int = 14):
    """
    Prepara X, y para entrenamiento eliminando filas con NaN por lags.
    """
    df_feat = engineer_features(df)
    df_clean = df_feat.dropna().reset_index(drop=True)
    
    if len(df_clean) < min_rows:
        raise ValueError(
            f"Tras aplicar lags solo quedan {len(df_clean)} filas válidas. "
            f"Se necesitan al menos {min_rows}. Añade más meses de histórico."
        )
    
    features = get_feature_columns(df_clean)
    X = df_clean[features]
    y = df_clean["ventas"]
    dates = df_clean["fecha"]
    return X, y, dates, features

def prepare_prediction_row(df: pd.DataFrame, features: list[str]) -> pd.DataFrame:
    """
    Construye la fila de features para el mes siguiente (el que aún no existe).
    """
    df_feat = engineer_features(df)
    last_row = df_feat.iloc[[-1]].copy()
    
    next_date = last_row["fecha"].values[0]
    next_date = pd.Timestamp(next_date) + pd.DateOffset(months=1)
    
    # Actualizar features temporales para el mes siguiente
    last_row["fecha"]     = next_date
    last_row["mes"]       = next_date.month
    last_row["trimestre"] = next_date.quarter
    last_row["anio"]      = next_date.year
    last_row["mes_sin"]   = np.sin(2 * np.pi * next_date.month / 12)
    last_row["mes_cos"]   = np.cos(2 * np.pi * next_date.month / 12)
    last_row["trim_sin"]  = np.sin(2 * np.pi * next_date.quarter / 4)
    last_row["trim_cos"]  = np.cos(2 * np.pi * next_date.quarter / 4)
    mes_str = f"{next_date.month:02d}"
    last_row["festivos_mes"] = sum(1 for h in SPANISH_HOLIDAYS if h.startswith(mes_str))
    last_row["es_navidad"] = int(next_date.month in [11, 12])
    last_row["es_verano"]  = int(next_date.month in [6, 7, 8])
    last_row["es_q1"]      = int(next_date.month == 1)
    last_row["tendencia"]  = len(df)
    
    return last_row[features], next_date

def save_historic(df: pd.DataFrame):
    ensure_data_dir()
    df.to_csv(HISTORIC_FILE, index=False)

def load_historic() -> pd.DataFrame | None:
    if not HISTORIC_FILE.exists():
        return None
    df = pd.read_csv(HISTORIC_FILE, parse_dates=["fecha"])
    return df.sort_values("fecha").reset_index(drop=True)

def append_real_sale(fecha: str, venta_real: float, prediccion: float) -> pd.DataFrame:
    """
    Añade una venta real al histórico y registra el error de predicción.
    """
    df = load_historic()
    fecha_ts = pd.Timestamp(fecha).to_period("M").to_timestamp()
    
    # Actualizar o insertar en histórico
    mask = df["fecha"] == fecha_ts
    if mask.any():
        df.loc[mask, "ventas"] = venta_real
    else:
        new_row = {"fecha": fecha_ts, "ventas": venta_real}
        df = pd.concat([df, pd.DataFrame([new_row])], ignore_index=True)
    
    df = df.sort_values("fecha").reset_index(drop=True)
    save_historic(df)
    
    # Registrar en historial de predicciones
    error_abs = abs(venta_real - prediccion)
    error_pct = (error_abs / venta_real * 100) if venta_real != 0 else 0
    
    pred_row = {
        "fecha": fecha_ts,
        "prediccion": prediccion,
        "real": venta_real,
        "error_absoluto": error_abs,
        "error_pct": error_pct,
        "registrado_en": datetime.now().isoformat(),
    }
    
    if PREDICTIONS_FILE.exists():
        pred_df = pd.read_csv(PREDICTIONS_FILE, parse_dates=["fecha"])
        mask_p = pred_df["fecha"] == fecha_ts
        if mask_p.any():
            pred_df.loc[mask_p] = pd.DataFrame([pred_row]).values
        else:
            pred_df = pd.concat([pred_df, pd.DataFrame([pred_row])], ignore_index=True)
    else:
        pred_df = pd.DataFrame([pred_row])
    
    pred_df.to_csv(PREDICTIONS_FILE, index=False)
    return df

def load_predictions() -> pd.DataFrame | None:
    if not PREDICTIONS_FILE.exists():
        return None
    return pd.read_csv(PREDICTIONS_FILE, parse_dates=["fecha"])

def save_prediction_record(fecha, prediccion: float):
    """Guarda una predicción sin valor real aún (pendiente de confirmar)."""
    ensure_data_dir()
    pred_row = {
        "fecha": pd.Timestamp(fecha),
        "prediccion": prediccion,
        "real": np.nan,
        "error_absoluto": np.nan,
        "error_pct": np.nan,
        "registrado_en": datetime.now().isoformat(),
    }
    if PREDICTIONS_FILE.exists():
        pred_df = pd.read_csv(PREDICTIONS_FILE, parse_dates=["fecha"])
        fecha_ts = pd.Timestamp(fecha)
        if not (pred_df["fecha"] == fecha_ts).any():
            pred_df = pd.concat([pred_df, pd.DataFrame([pred_row])], ignore_index=True)
            pred_df.to_csv(PREDICTIONS_FILE, index=False)
    else:
        pd.DataFrame([pred_row]).to_csv(PREDICTIONS_FILE, index=False)
