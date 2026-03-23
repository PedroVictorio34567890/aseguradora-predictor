"""
Módulo de modelo ML para predicción de ventas.
Encapsula entrenamiento, evaluación, persistencia y reentrenamiento incremental.
Usa XGBoost como modelo principal con validación temporal cruzada.
"""

import numpy as np
import pandas as pd
import pickle
import json
from pathlib import Path
from datetime import datetime
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import TimeSeriesSplit
import xgboost as xgb
import warnings
warnings.filterwarnings("ignore")

MODELS_DIR = Path("models")
MODEL_FILE  = MODELS_DIR / "modelo.pkl"
SCALER_FILE = MODELS_DIR / "scaler.pkl"
META_FILE   = MODELS_DIR / "metadata.json"

def ensure_models_dir():
    MODELS_DIR.mkdir(exist_ok=True)

# ── Entrenamiento ────────────────────────────────────────────────────────────

def train_model(
    X: pd.DataFrame,
    y: pd.Series,
    dates: pd.Series,
    feature_names: list[str],
    n_splits: int = 3,
) -> dict:
    """
    Entrena XGBoost con validación temporal cruzada.
    Devuelve un dict con el modelo, métricas y metadatos.
    """
    ensure_models_dir()

    # Escalar features
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    # Parámetros XGBoost optimizados para series temporales
    params = {
        "n_estimators":        300,
        "max_depth":           4,
        "learning_rate":       0.05,
        "subsample":           0.8,
        "colsample_bytree":    0.8,
        "min_child_weight":    3,
        "reg_alpha":           0.1,
        "reg_lambda":          1.0,
        "random_state":        42,
        "n_jobs":             -1,
        "objective":          "reg:squarederror",
        "eval_metric":        "mae",
    }

    # Validación cruzada temporal
    tscv   = TimeSeriesSplit(n_splits=min(n_splits, len(X) // 4))
    cv_maes, cv_rmses, cv_r2s = [], [], []

    for train_idx, val_idx in tscv.split(X_scaled):
        X_tr, X_val = X_scaled[train_idx], X_scaled[val_idx]
        y_tr, y_val = y.iloc[train_idx], y.iloc[val_idx]

        m = xgb.XGBRegressor(**params)
        m.fit(
            X_tr, y_tr,
            eval_set=[(X_val, y_val)],
            verbose=False,
        )
        preds = m.predict(X_val)
        preds = np.maximum(preds, 0)

        cv_maes.append(mean_absolute_error(y_val, preds))
        cv_rmses.append(np.sqrt(mean_squared_error(y_val, preds)))
        cv_r2s.append(r2_score(y_val, preds))

    # Modelo final entrenado sobre todos los datos
    model = xgb.XGBRegressor(**params)
    model.fit(X_scaled, y, verbose=False)

    # Importancia de features
    importance = dict(zip(feature_names, model.feature_importances_.tolist()))
    importance_sorted = dict(
        sorted(importance.items(), key=lambda x: x[1], reverse=True)[:15]
    )

    metrics = {
        "mae":       float(np.mean(cv_maes)),
        "rmse":      float(np.mean(cv_rmses)),
        "r2":        float(np.mean(cv_r2s)),
        "mae_std":   float(np.std(cv_maes)),
        "mape":      float(np.mean(cv_maes) / y.mean() * 100),
        "n_samples": int(len(X)),
        "n_features": int(X.shape[1]),
    }

    metadata = {
        "trained_at":      datetime.now().isoformat(),
        "metrics":         metrics,
        "feature_names":   feature_names,
        "feature_importance": importance_sorted,
        "n_retrain":       _get_retrain_count() + 1,
        "last_date_train": str(dates.max()),
        "params":          params,
    }

    # Persistir
    with open(MODEL_FILE,  "wb") as f: pickle.dump(model,  f)
    with open(SCALER_FILE, "wb") as f: pickle.dump(scaler, f)
    with open(META_FILE,   "w")  as f: json.dump(metadata, f, indent=2, default=str)

    return {"model": model, "scaler": scaler, "metrics": metrics, "metadata": metadata}

# ── Predicción ───────────────────────────────────────────────────────────────

def predict_next_month(X_row: pd.DataFrame) -> tuple[float, float]:
    """
    Devuelve (prediccion, intervalo_confianza_80pct).
    """
    model, scaler, meta = load_model_artifacts()
    X_scaled = scaler.transform(X_row)

    pred = float(model.predict(X_scaled)[0])
    pred = max(pred, 0)

    # Intervalo basado en RMSE del entrenamiento
    rmse = meta["metrics"].get("rmse", pred * 0.1)
    ci   = rmse * 1.28  # ~80% intervalo de confianza

    return pred, ci

# ── Carga de artefactos ──────────────────────────────────────────────────────

def load_model_artifacts():
    if not MODEL_FILE.exists():
        raise FileNotFoundError("No hay modelo entrenado. Ve a 'Entrenar modelo' primero.")
    with open(MODEL_FILE,  "rb") as f: model  = pickle.load(f)
    with open(SCALER_FILE, "rb") as f: scaler = pickle.load(f)
    with open(META_FILE,   "r")  as f: meta   = json.load(f)
    return model, scaler, meta

def model_exists() -> bool:
    return MODEL_FILE.exists() and SCALER_FILE.exists()

def load_metadata() -> dict | None:
    if not META_FILE.exists():
        return None
    with open(META_FILE) as f:
        return json.load(f)

# ── Utilidades ───────────────────────────────────────────────────────────────

def _get_retrain_count() -> int:
    meta = load_metadata()
    if meta:
        return meta.get("n_retrain", 0)
    return 0

def get_model_summary() -> dict:
    """
    Resumen legible del estado actual del modelo.
    """
    meta = load_metadata()
    if not meta:
        return {"estado": "Sin entrenar"}

    m = meta["metrics"]
    return {
        "estado":          "Entrenado",
        "entrenado_el":    meta.get("trained_at", "N/A"),
        "n_reentrenamientos": meta.get("n_retrain", 1),
        "muestras":        m.get("n_samples", "N/A"),
        "mae":             f"{m.get('mae', 0):,.0f} €",
        "rmse":            f"{m.get('rmse', 0):,.0f} €",
        "r2":              f"{m.get('r2', 0):.3f}",
        "mape":            f"{m.get('mape', 0):.1f} %",
        "ultimo_dato":     meta.get("last_date_train", "N/A"),
    }
