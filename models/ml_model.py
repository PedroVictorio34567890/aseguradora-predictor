"""
Módulo de modelo ML para predicción de ventas — versión sin XGBoost.
Usa un ensemble de 3 modelos nativos de scikit-learn:
  1. GradientBoostingRegressor  (equivalente a XGBoost, puro Python)
  2. RandomForestRegressor       (robusto con pocos datos)
  3. Ridge                       (lineal regularizado, muy estable)
El resultado final es la media ponderada por R² de validación de los tres.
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
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import Ridge
import warnings
warnings.filterwarnings("ignore")

MODELS_DIR = Path("models")
MODEL_FILE  = MODELS_DIR / "modelo.pkl"
SCALER_FILE = MODELS_DIR / "scaler.pkl"
META_FILE   = MODELS_DIR / "metadata.json"

def ensure_models_dir():
    MODELS_DIR.mkdir(exist_ok=True)

# ── Definición de modelos candidatos ────────────────────────────────────────

def _build_models():
    return {
        "GradientBoosting": GradientBoostingRegressor(
            n_estimators=200,
            max_depth=4,
            learning_rate=0.05,
            subsample=0.8,
            min_samples_leaf=3,
            random_state=42,
        ),
        "RandomForest": RandomForestRegressor(
            n_estimators=300,
            max_depth=6,
            min_samples_leaf=3,
            max_features=0.7,
            random_state=42,
            n_jobs=-1,
        ),
        "Ridge": Ridge(
            alpha=10.0,
        ),
    }

# ── Entrenamiento ────────────────────────────────────────────────────────────

def train_model(
    X: pd.DataFrame,
    y: pd.Series,
    dates: pd.Series,
    feature_names: list[str],
    n_splits: int = 3,
) -> dict:
    """
    Entrena el ensemble con validación temporal cruzada.
    Devuelve dict con modelo, métricas y metadatos.
    """
    ensure_models_dir()

    scaler   = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    tscv = TimeSeriesSplit(n_splits=min(n_splits, len(X) // 4))
    candidates = _build_models()

    # Evaluar cada modelo en validación cruzada temporal
    cv_scores = {name: {"mae": [], "rmse": [], "r2": []} for name in candidates}

    for train_idx, val_idx in tscv.split(X_scaled):
        X_tr, X_val = X_scaled[train_idx], X_scaled[val_idx]
        y_tr, y_val = y.iloc[train_idx], y.iloc[val_idx]

        for name, model in candidates.items():
            m = model.__class__(**model.get_params())
            m.fit(X_tr, y_tr)
            preds = np.maximum(m.predict(X_val), 0)

            cv_scores[name]["mae"].append(mean_absolute_error(y_val, preds))
            cv_scores[name]["rmse"].append(np.sqrt(mean_squared_error(y_val, preds)))
            cv_scores[name]["r2"].append(r2_score(y_val, preds))

    # Calcular R² medio de cada modelo para ponderación
    mean_r2 = {
        name: float(np.mean(scores["r2"]))
        for name, scores in cv_scores.items()
    }
    # Pesos proporcionales al R² (solo modelos con R² > 0)
    positive_r2 = {k: max(v, 0) for k, v in mean_r2.items()}
    total = sum(positive_r2.values()) or 1.0
    weights = {k: v / total for k, v in positive_r2.items()}

    # Entrenar todos los modelos sobre el dataset completo
    trained_models = {}
    for name, model in candidates.items():
        m = model.__class__(**model.get_params())
        m.fit(X_scaled, y)
        trained_models[name] = m

    # Métricas ensemble (promedio ponderado en CV)
    all_maes  = [np.mean(cv_scores[n]["mae"])  for n in candidates]
    all_rmses = [np.mean(cv_scores[n]["rmse"]) for n in candidates]
    all_r2s   = [np.mean(cv_scores[n]["r2"])   for n in candidates]

    # Importancia de features (GradientBoosting y RandomForest la tienen)
    importance_raw = {}
    for name in ["GradientBoosting", "RandomForest"]:
        imp = trained_models[name].feature_importances_
        for feat, val in zip(feature_names, imp):
            importance_raw[feat] = importance_raw.get(feat, 0) + val * weights[name]
    importance_sorted = dict(
        sorted(importance_raw.items(), key=lambda x: x[1], reverse=True)[:15]
    )

    metrics = {
        "mae":        float(np.mean(all_maes)),
        "rmse":       float(np.mean(all_rmses)),
        "r2":         float(np.mean(all_r2s)),
        "mae_std":    float(np.std(all_maes)),
        "mape":       float(np.mean(all_maes) / y.mean() * 100),
        "n_samples":  int(len(X)),
        "n_features": int(X.shape[1]),
        "model_scores": {
            name: {
                "mae":    float(np.mean(cv_scores[name]["mae"])),
                "r2":     float(np.mean(cv_scores[name]["r2"])),
                "weight": float(weights[name]),
            }
            for name in candidates
        },
    }

    metadata = {
        "trained_at":         datetime.now().isoformat(),
        "metrics":            metrics,
        "feature_names":      feature_names,
        "feature_importance": importance_sorted,
        "n_retrain":          _get_retrain_count() + 1,
        "last_date_train":    str(dates.max()),
        "ensemble_weights":   weights,
        "backend":            "sklearn-ensemble (sin XGBoost)",
    }

    # Persistir todo junto
    artifact = {"models": trained_models, "weights": weights}
    with open(MODEL_FILE,  "wb") as f: pickle.dump(artifact, f)
    with open(SCALER_FILE, "wb") as f: pickle.dump(scaler,   f)
    with open(META_FILE,   "w")  as f: json.dump(metadata, f, indent=2, default=str)

    return {"model": artifact, "scaler": scaler, "metrics": metrics, "metadata": metadata}

# ── Predicción ───────────────────────────────────────────────────────────────

def predict_next_month(X_row: pd.DataFrame) -> tuple[float, float]:
    """
    Predicción ensemble ponderada por R² de cada modelo.
    Devuelve (prediccion, intervalo_confianza_80pct).
    """
    artifact, scaler, meta = load_model_artifacts()
    X_scaled = scaler.transform(X_row)

    models  = artifact["models"]
    weights = artifact["weights"]

    # Predicción ponderada
    pred = sum(
        weights[name] * max(float(m.predict(X_scaled)[0]), 0)
        for name, m in models.items()
    )

    # Dispersión entre modelos como medida de incertidumbre
    individual_preds = [
        max(float(m.predict(X_scaled)[0]), 0)
        for m in models.values()
    ]
    spread = float(np.std(individual_preds))
    rmse   = meta["metrics"].get("rmse", pred * 0.1)
    ci     = max(rmse, spread) * 1.28  # 80% intervalo de confianza

    return pred, ci

# ── Carga de artefactos ──────────────────────────────────────────────────────

def load_model_artifacts():
    if not MODEL_FILE.exists():
        raise FileNotFoundError("No hay modelo entrenado. Ve a 'Entrenar modelo' primero.")
    with open(MODEL_FILE,  "rb") as f: artifact = pickle.load(f)
    with open(SCALER_FILE, "rb") as f: scaler   = pickle.load(f)
    with open(META_FILE,   "r")  as f: meta      = json.load(f)
    return artifact, scaler, meta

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
    meta = load_metadata()
    if not meta:
        return {"estado": "Sin entrenar"}

    m = meta["metrics"]
    return {
        "estado":             "Entrenado",
        "entrenado_el":       meta.get("trained_at", "N/A"),
        "n_reentrenamientos": meta.get("n_retrain", 1),
        "muestras":           m.get("n_samples", "N/A"),
        "mae":                f"{m.get('mae', 0):,.0f} €",
        "rmse":               f"{m.get('rmse', 0):,.0f} €",
        "r2":                 f"{m.get('r2', 0):.3f}",
        "mape":               f"{m.get('mape', 0):.1f} %",
        "ultimo_dato":        meta.get("last_date_train", "N/A"),
        "backend":            meta.get("backend", "sklearn-ensemble"),
    }
