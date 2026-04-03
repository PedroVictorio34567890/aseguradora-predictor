"""
Módulo de predicción por agente.
Entrena un modelo XGBoost independiente por cada agente usando el mismo
pipeline de features que el modelo global. No modifica ningún fichero existente.
"""

import pandas as pd
import numpy as np
import pickle
import json
from pathlib import Path
import warnings
warnings.filterwarnings("ignore")

from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import TimeSeriesSplit
import xgboost as xgb

DATA_DIR   = Path("data")
AGENTS_FILE = DATA_DIR / "agentes_historico.csv"
AGENTS_MODELS_DIR = Path("models") / "agentes"

SPANISH_HOLIDAYS = [
    "01-01","01-06","05-01","08-15",
    "10-12","11-01","12-06","12-08","12-25",
]

# ── Helpers de features (misma lógica que data_pipeline) ─────────────────────

def _engineer_agent_features(df: pd.DataFrame, target_col: str = "primas_generadas") -> pd.DataFrame:
    df = df.copy()
    df["fecha"] = pd.to_datetime(df["fecha"])
    df = df.sort_values("fecha").reset_index(drop=True)

    df["mes"]       = df["fecha"].dt.month
    df["trimestre"] = df["fecha"].dt.quarter
    df["anio"]      = df["fecha"].dt.year
    df["mes_sin"]   = np.sin(2 * np.pi * df["mes"] / 12)
    df["mes_cos"]   = np.cos(2 * np.pi * df["mes"] / 12)
    df["trim_sin"]  = np.sin(2 * np.pi * df["trimestre"] / 4)
    df["trim_cos"]  = np.cos(2 * np.pi * df["trimestre"] / 4)

    def count_hol(row):
        ms = row["fecha"].strftime("%m")
        return sum(1 for h in SPANISH_HOLIDAYS if h.startswith(ms))
    df["festivos_mes"] = df.apply(count_hol, axis=1)

    df["es_navidad"] = df["mes"].isin([11,12]).astype(int)
    df["es_verano"]  = df["mes"].isin([6,7,8]).astype(int)
    df["es_q1"]      = (df["mes"] == 1).astype(int)

    v = df[target_col]
    for lag in [1, 2, 3, 6, 12]:
        df[f"lag{lag}"] = v.shift(lag)
    df["media_3m"]  = v.shift(1).rolling(3).mean()
    df["media_6m"]  = v.shift(1).rolling(6).mean()
    df["pct_1m"]    = v.shift(1).pct_change(1)
    df["pct_3m"]    = v.shift(1).pct_change(3)
    df["std_3m"]    = v.shift(1).rolling(3).std()
    df["tendencia"] = np.arange(len(df))

    # Columnas extra del CSV de agentes si existen
    for col in ["n_polizas","n_renovaciones","tasa_retencion"]:
        if col in df.columns:
            df[f"{col}_lag1"] = df[col].shift(1)

    return df

def _feature_cols(df: pd.DataFrame, target_col: str) -> list[str]:
    exclude = {"fecha", target_col, "agente", "zona"}
    return [c for c in df.columns if c not in exclude]

# ── Guardar / cargar modelos por agente ───────────────────────────────────────

def _agent_model_path(agente: str):
    AGENTS_MODELS_DIR.mkdir(parents=True, exist_ok=True)
    safe = agente.replace(" ","_").replace("/","_")
    return AGENTS_MODELS_DIR / f"{safe}.pkl"

def _save_agent_model(agente: str, model, scaler, features: list):
    path = _agent_model_path(agente)
    with open(path, "wb") as f:
        pickle.dump({"model": model, "scaler": scaler, "features": features}, f)

def _load_agent_model(agente: str):
    path = _agent_model_path(agente)
    if not path.exists():
        return None, None, None
    with open(path, "rb") as f:
        d = pickle.load(f)
    return d["model"], d["scaler"], d["features"]

# ── Carga del CSV de agentes ──────────────────────────────────────────────────

def save_agents_historic(df: pd.DataFrame):
    DATA_DIR.mkdir(exist_ok=True)
    df.to_csv(AGENTS_FILE, index=False)

def load_agents_historic() -> pd.DataFrame | None:
    if not AGENTS_FILE.exists():
        return None
    return pd.read_csv(AGENTS_FILE, parse_dates=["fecha"])

def agents_data_exists() -> bool:
    return AGENTS_FILE.exists()

def get_agent_list() -> list[str]:
    df = load_agents_historic()
    if df is None or "agente" not in df.columns:
        return []
    return sorted(df["agente"].dropna().unique().tolist())

# ── Entrenamiento por agente ──────────────────────────────────────────────────

def train_agent_models(agents_df: pd.DataFrame) -> dict:
    """
    Entrena un modelo XGBoost por cada agente.
    Devuelve dict {agente: {"mae": float, "mape": float, "n_meses": int}}
    """
    agents_df = agents_df.copy()
    agents_df["fecha"] = pd.to_datetime(agents_df["fecha"]).dt.to_period("M").dt.to_timestamp()

    target_col = "primas_generadas" if "primas_generadas" in agents_df.columns else "ventas"
    agentes    = agents_df["agente"].dropna().unique()
    resultados = {}

    params = {
        "n_estimators": 200, "max_depth": 3, "learning_rate": 0.08,
        "subsample": 0.8, "colsample_bytree": 0.8, "min_child_weight": 2,
        "reg_alpha": 0.1, "reg_lambda": 1.0, "random_state": 42,
        "n_jobs": -1, "objective": "reg:squarederror",
    }

    for agente in agentes:
        df_ag = agents_df[agents_df["agente"] == agente].copy()
        df_ag = df_ag.sort_values("fecha").reset_index(drop=True)

        if len(df_ag) < 14:
            resultados[agente] = {"mae": None, "mape": None, "n_meses": len(df_ag), "error": "Pocos datos"}
            continue

        try:
            df_feat = _engineer_agent_features(df_ag, target_col)
            df_clean = df_feat.dropna().reset_index(drop=True)
            if len(df_clean) < 8:
                resultados[agente] = {"mae": None, "mape": None, "n_meses": len(df_ag), "error": "Pocos datos tras lags"}
                continue

            features = _feature_cols(df_clean, target_col)
            X = df_clean[features].values
            y = df_clean[target_col].values

            scaler  = StandardScaler()
            X_scaled = scaler.fit_transform(X)

            tscv = TimeSeriesSplit(n_splits=min(3, len(X)//4))
            maes = []
            for tr, val in tscv.split(X_scaled):
                m = xgb.XGBRegressor(**params)
                m.fit(X_scaled[tr], y[tr], verbose=False)
                preds = np.maximum(m.predict(X_scaled[val]), 0)
                maes.append(np.mean(np.abs(y[val] - preds)))

            model = xgb.XGBRegressor(**params)
            model.fit(X_scaled, y, verbose=False)

            _save_agent_model(agente, model, scaler, features)

            mae  = float(np.mean(maes))
            mape = mae / np.mean(y) * 100 if np.mean(y) > 0 else 0
            resultados[agente] = {"mae": mae, "mape": mape, "n_meses": len(df_ag), "error": None}

        except Exception as e:
            resultados[agente] = {"mae": None, "mape": None, "n_meses": len(df_ag), "error": str(e)}

    return resultados

# ── Predicción por agente ─────────────────────────────────────────────────────

def predict_all_agents(agents_df: pd.DataFrame) -> pd.DataFrame:
    """
    Genera la predicción del próximo mes para cada agente.
    Devuelve DataFrame con columnas: agente, zona, prediccion, variacion_pct
    """
    agents_df = agents_df.copy()
    agents_df["fecha"] = pd.to_datetime(agents_df["fecha"]).dt.to_period("M").dt.to_timestamp()

    target_col = "primas_generadas" if "primas_generadas" in agents_df.columns else "ventas"
    agentes    = agents_df["agente"].dropna().unique()
    rows       = []

    for agente in agentes:
        df_ag = agents_df[agents_df["agente"] == agente].copy()
        df_ag = df_ag.sort_values("fecha").reset_index(drop=True)

        model, scaler, features = _load_agent_model(agente)
        if model is None:
            continue

        try:
            df_feat   = _engineer_agent_features(df_ag, target_col)
            last_row  = df_feat.iloc[[-1]].copy()
            next_date = pd.Timestamp(last_row["fecha"].values[0]) + pd.DateOffset(months=1)

            # Actualizar features temporales al mes siguiente
            last_row["fecha"]     = next_date
            last_row["mes"]       = next_date.month
            last_row["trimestre"] = next_date.quarter
            last_row["anio"]      = next_date.year
            last_row["mes_sin"]   = np.sin(2 * np.pi * next_date.month / 12)
            last_row["mes_cos"]   = np.cos(2 * np.pi * next_date.month / 12)
            last_row["trim_sin"]  = np.sin(2 * np.pi * next_date.quarter / 4)
            last_row["trim_cos"]  = np.cos(2 * np.pi * next_date.quarter / 4)
            ms = f"{next_date.month:02d}"
            last_row["festivos_mes"] = sum(1 for h in SPANISH_HOLIDAYS if h.startswith(ms))
            last_row["es_navidad"] = int(next_date.month in [11,12])
            last_row["es_verano"]  = int(next_date.month in [6,7,8])
            last_row["es_q1"]      = int(next_date.month == 1)
            last_row["tendencia"]  = len(df_ag)

            # Solo las features que conoce el modelo
            available = [f for f in features if f in last_row.columns]
            X_row = last_row[available].values
            if len(available) < len(features):
                missing_f = [f for f in features if f not in last_row.columns]
                for mf in missing_f:
                    X_row = np.append(X_row, 0)
                X_row = X_row.reshape(1, -1)
            else:
                X_row = X_row.reshape(1, -1)

            X_scaled = scaler.transform(X_row)
            pred = float(max(model.predict(X_scaled)[0], 0))

            # Variación respecto al mes anterior
            ultimo_val = float(df_ag[target_col].iloc[-1])
            var_pct = ((pred - ultimo_val) / ultimo_val * 100) if ultimo_val > 0 else 0

            zona = df_ag["zona"].iloc[-1] if "zona" in df_ag.columns else "—"

            rows.append({
                "agente":      agente,
                "zona":        zona,
                "prediccion":  pred,
                "ultimo_real": ultimo_val,
                "variacion_pct": var_pct,
                "next_date":   next_date,
            })
        except Exception:
            continue

    if not rows:
        return pd.DataFrame()

    result = pd.DataFrame(rows)
    result = result.sort_values("prediccion", ascending=False).reset_index(drop=True)
    return result

# ── Estado de modelos ─────────────────────────────────────────────────────────

def agents_models_exist() -> bool:
    if not AGENTS_MODELS_DIR.exists():
        return False
    return len(list(AGENTS_MODELS_DIR.glob("*.pkl"))) > 0

def get_agents_model_summary() -> dict:
    if not AGENTS_MODELS_DIR.exists():
        return {}
    models = list(AGENTS_MODELS_DIR.glob("*.pkl"))
    return {"n_modelos": len(models), "agentes": [m.stem.replace("_"," ") for m in models]}

# ── Registrar venta real por agente ───────────────────────────────────────────

AGENTS_PRED_FILE = DATA_DIR / "predicciones_agentes.csv"

def save_agent_prediction(agente: str, fecha, prediccion: float):
    """Guarda una predicción de agente pendiente de confirmar."""
    import numpy as np
    DATA_DIR.mkdir(exist_ok=True)
    row = {
        "fecha": pd.Timestamp(fecha),
        "agente": agente,
        "prediccion": prediccion,
        "real": np.nan,
        "error_absoluto": np.nan,
        "error_pct": np.nan,
    }
    if AGENTS_PRED_FILE.exists():
        df = pd.read_csv(AGENTS_PRED_FILE, parse_dates=["fecha"])
        mask = (df["agente"] == agente) & (df["fecha"] == pd.Timestamp(fecha))
        if not mask.any():
            df = pd.concat([df, pd.DataFrame([row])], ignore_index=True)
            df.to_csv(AGENTS_PRED_FILE, index=False)
    else:
        pd.DataFrame([row]).to_csv(AGENTS_PRED_FILE, index=False)

def load_agent_predictions() -> pd.DataFrame | None:
    """Carga el historial de predicciones por agente."""
    if not AGENTS_PRED_FILE.exists():
        return None
    return pd.read_csv(AGENTS_PRED_FILE, parse_dates=["fecha"])

def append_real_agent_sale(agente: str, fecha, venta_real: float, prediccion: float) -> pd.DataFrame:
    """
    Registra la venta real de un agente en su histórico y actualiza
    el fichero de predicciones. Devuelve el histórico actualizado.
    """
    import numpy as np
    from datetime import datetime

    fecha_ts = pd.Timestamp(fecha).to_period("M").to_timestamp()

    # 1. Actualizar histórico de agentes
    df = load_agents_historic()
    if df is not None:
        mask = (df["agente"] == agente) & (
            df["fecha"].dt.to_period("M").dt.to_timestamp() == fecha_ts
        )
        if mask.any():
            df.loc[mask, "primas_generadas"] = venta_real
        else:
            new_row = {"fecha": fecha_ts, "agente": agente, "primas_generadas": venta_real}
            df = pd.concat([df, pd.DataFrame([new_row])], ignore_index=True)
        df = df.sort_values(["agente","fecha"]).reset_index(drop=True)
        save_agents_historic(df)
    
    # 2. Actualizar fichero de predicciones por agente
    error_abs = abs(venta_real - prediccion)
    error_pct = error_abs / venta_real * 100 if venta_real != 0 else 0

    pred_row = {
        "fecha": fecha_ts,
        "agente": agente,
        "prediccion": prediccion,
        "real": venta_real,
        "error_absoluto": error_abs,
        "error_pct": error_pct,
        "registrado_en": datetime.now().isoformat(),
    }

    if AGENTS_PRED_FILE.exists():
        pred_df = pd.read_csv(AGENTS_PRED_FILE, parse_dates=["fecha"])
        mask_p = (pred_df["agente"] == agente) & (pred_df["fecha"] == fecha_ts)
        if mask_p.any():
            for k, v in pred_row.items():
                pred_df.loc[mask_p, k] = v
        else:
            pred_df = pd.concat([pred_df, pd.DataFrame([pred_row])], ignore_index=True)
    else:
        pred_df = pd.DataFrame([pred_row])

    pred_df.to_csv(AGENTS_PRED_FILE, index=False)
    return load_agents_historic()

def get_pending_agent_predictions() -> list[dict]:
    """
    Devuelve lista de {agente, fecha, prediccion} pendientes de confirmar.
    """
    pred_df = load_agent_predictions()
    if pred_df is None:
        return []
    pending = pred_df[pred_df["real"].isna()]
    return pending[["agente","fecha","prediccion"]].to_dict("records")
