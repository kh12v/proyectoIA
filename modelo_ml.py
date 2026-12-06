"""
Fase 1: Modelo Predictivo Multi-Horizonte (24 horas) con XGBoost.
- Construye ~38 features simples y estrictamente causales (<= t).
- Entrena MultiOutputRegressor(XGBRegressor) únicamente en split == 'train' (cero data leakage).
- Evalúa MAE, RMSE y R² en split == 'test' frente a un baseline de Persistencia 24h.
"""
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from sklearn.multioutput import MultiOutputRegressor
from xgboost import XGBRegressor

BASE_DIR = Path(__file__).resolve().parent
MODELS_DIR = BASE_DIR / "models"
HORIZONTE = 24


def construir_features(df: pd.DataFrame) -> pd.DataFrame:
    """Construye una tabla simple de ~38 features estrictamente causales en t."""
    feats = {}

    # 1. Estado meteorológico actual en t
    for col in ["temp_c", "hr_pct", "rad_wm2", "viento_ms", "rafaga_kmh", "precip_mm", "vpd_kpa", "et0_mm_h", "wdel_pct"]:
        feats[col] = df[col].values

    # 2. Tiempo cíclico y radiación astronómica en t
    hora = df.index.hour.values
    doy = df.index.dayofyear.values
    feats["hora_sin"] = np.sin(2.0 * np.pi * hora / 24.0)
    feats["hora_cos"] = np.cos(2.0 * np.pi * hora / 24.0)
    feats["doy_sin"] = np.sin(2.0 * np.pi * doy / 365.25)
    feats["doy_cos"] = np.cos(2.0 * np.pi * doy / 365.25)
    feats["ra_mj"] = df["ra_mj"].values

    # 3. Rezagos clave (inercia reciente + mismo horario de días anteriores)
    for col in ["et0_mm_h", "wdel_pct"]:
        for lag in (1, 3, 6, 12, 24, 48):
            feats[f"{col}_lag{lag}"] = df[col].shift(lag).values

    for col in ["temp_c", "hr_pct", "viento_ms"]:
        for lag in (3, 24):
            feats[f"{col}_lag{lag}"] = df[col].shift(lag).values

    # 4. Resumen móvil de las últimas 24 horas
    for col in ["et0_mm_h", "wdel_pct", "temp_c", "hr_pct", "viento_ms"]:
        feats[f"{col}_media24h"] = df[col].rolling(24).mean().values
    feats["lluvia_acum_24h"] = df["precip_mm"].rolling(24).sum().values

    return pd.DataFrame(feats, index=df.index, dtype=np.float32)


def _metricas(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    err = y_pred - y_true
    mae = float(np.mean(np.abs(err)))
    rmse = float(np.sqrt(np.mean(err ** 2)))
    ss_res = float(np.sum(err ** 2))
    ss_tot = float(np.sum((y_true - np.mean(y_true)) ** 2))
    r2 = float(1.0 - ss_res / ss_tot) if ss_tot > 0 else 0.0
    return {"mae": mae, "rmse": rmse, "r2": r2}


def _crear_xgboost() -> MultiOutputRegressor:
    base = XGBRegressor(
        n_estimators=160,
        learning_rate=0.05,
        max_depth=5,
        subsample=0.8,
        colsample_bytree=0.8,
        tree_method="hist",
        random_state=42,
        n_jobs=-1,
    )
    return MultiOutputRegressor(base)


def entrenar_y_predecir(df: pd.DataFrame) -> dict:
    """
    Entrena los modelos XGBoost de 24 horas (ET0 y WDEL) en 'train',
    evalúa en 'test' y genera predicciones + pronóstico final para mañana.
    """
    X = construir_features(df)

    # Targets de las próximas 24 horas: t+1 .. t+24
    Y_et0 = pd.DataFrame({f"h{h}": df["et0_mm_h"].shift(-h) for h in range(1, HORIZONTE + 1)}, index=df.index)
    Y_wdel = pd.DataFrame({f"h{h}": df["wdel_pct"].shift(-h) for h in range(1, HORIZONTE + 1)}, index=df.index)

    # Baseline de referencia: Persistencia 24h (mismo horario del día anterior)
    P_et0 = pd.DataFrame({f"h{h}": df["et0_mm_h"].shift(24 - h) for h in range(1, HORIZONTE + 1)}, index=df.index)
    P_wdel = pd.DataFrame({f"h{h}": df["wdel_pct"].shift(24 - h) for h in range(1, HORIZONTE + 1)}, index=df.index)

    valid_x = ~X.isna().any(axis=1)
    valid_y = (~Y_et0.isna().any(axis=1)) & (~Y_wdel.isna().any(axis=1))

    # Cero data leakage: en train descartamos las últimas 24h como orígenes para no invadir test
    train_mask = valid_x & valid_y & (df["split"] == "train") & (df["split"].shift(-HORIZONTE) == "train")
    test_mask = valid_x & valid_y & (df["split"] == "test")

    assert df.index[train_mask].max() + pd.Timedelta(hours=HORIZONTE) < df.index[test_mask].min()

    X_train, X_test = X.loc[train_mask], X.loc[test_mask]

    # Entrenamiento en TRAIN
    modelo_et0 = _crear_xgboost().fit(X_train, Y_et0.loc[train_mask])
    modelo_wdel = _crear_xgboost().fit(X_train, Y_wdel.loc[train_mask])

    # Guardar modelos en models/ (ignorados por Git en .gitignore)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(modelo_et0, MODELS_DIR / "modelo_et0_xgb.joblib", compress=3)
    joblib.dump(modelo_wdel, MODELS_DIR / "modelo_wdel_xgb.joblib", compress=3)

    # Predicción y post-procesamiento físico en TEST
    pred_et0 = np.clip(modelo_et0.predict(X_test), 0.0, None)
    pred_wdel = np.clip(modelo_wdel.predict(X_test), 1.0, 60.0)

    yt_et0, yt_wdel = Y_et0.loc[test_mask].values, Y_wdel.loc[test_mask].values
    p_et0, p_wdel = P_et0.loc[test_mask].values, P_wdel.loc[test_mask].values

    metricas = {
        "n_features": X.shape[1],
        "n_train": int(train_mask.sum()),
        "n_test": int(test_mask.sum()),
        "et0_ml": _metricas(yt_et0, pred_et0),
        "et0_persistencia": _metricas(yt_et0, p_et0),
        "wdel_ml": _metricas(yt_wdel, pred_wdel),
        "wdel_persistencia": _metricas(yt_wdel, p_wdel),
        "et0_rmse_por_h": [float(np.sqrt(np.mean((pred_et0[:, i] - yt_et0[:, i]) ** 2))) for i in range(HORIZONTE)],
        "et0_pers_rmse_por_h": [float(np.sqrt(np.mean((p_et0[:, i] - yt_et0[:, i]) ** 2))) for i in range(HORIZONTE)],
        "wdel_rmse_por_h": [float(np.sqrt(np.mean((pred_wdel[:, i] - yt_wdel[:, i]) ** 2))) for i in range(HORIZONTE)],
        "wdel_pers_rmse_por_h": [float(np.sqrt(np.mean((p_wdel[:, i] - yt_wdel[:, i]) ** 2))) for i in range(HORIZONTE)],
    }

    # Tabla de predicciones indexada por fecha_origen para Fase 2
    cols_et0 = [f"et0_pred_h{h}" for h in range(1, HORIZONTE + 1)]
    cols_wdel = [f"wdel_pred_h{h}" for h in range(1, HORIZONTE + 1)]
    preds_test_df = pd.DataFrame(
        np.hstack([pred_et0, pred_wdel]),
        index=X_test.index,
        columns=cols_et0 + cols_wdel,
    )

    # Pronóstico operativo para las próximas 24 horas a partir del último dato disponible
    ultima_fila_x = X.iloc[[-1]]
    pronostico_manana = {
        "fecha_base": df.index[-1],
        "et0_24h": np.clip(modelo_et0.predict(ultima_fila_x)[0], 0.0, None),
        "wdel_24h": np.clip(modelo_wdel.predict(ultima_fila_x)[0], 1.0, 60.0),
    }

    return {
        "metricas": metricas,
        "preds_test": preds_test_df,
        "pronostico_manana": pronostico_manana,
    }
