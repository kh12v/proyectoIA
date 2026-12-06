from pathlib import Path
import numpy as np
import pandas as pd

from main import ARCHIVO_SALIDA_FINAL, calcular_ra_horario

HORIZON = 24
MAX_LOOKBACK = 72
TARGETS = ("et0_mm_h", "wdel_pct")

# Lista blanca estricta de columnas meteorológicas permitidas en t (excluye columnas del simulador de riego)
COLUMNAS_METEO_PERMITIDAS = [
    "temp_c",
    "hr_pct",
    "precip_mm",
    "rad_wm2",
    "rad_mj",
    "viento_ms",
    "rafaga_kmh",
    "dir_viento",
    "vpd_kpa",
    "et0_mm_h",
    "wdel_pct",
]


def cargar_dataset_simulado(ruta_csv: str | Path = ARCHIVO_SALIDA_FINAL) -> pd.DataFrame:
    """Carga el dataset simulado final verificando continuidad horaria estricta."""
    df = pd.read_csv(ruta_csv, index_col="fecha", parse_dates=True, encoding="utf-8")
    df = df.sort_index()

    diffs = df.index.to_series().diff().dropna()
    if not (diffs == pd.Timedelta(hours=1)).all():
        raise ValueError("El dataset de entrada tiene saltos temporales distintos de 1 hora.")
    return df


def _horas_desde_ultima_lluvia(precip: np.ndarray, tope: int = 168) -> np.ndarray:
    """Contador estrictamente causal de horas transcurridas desde la última lluvia (>0 mm)."""
    out = np.empty(len(precip), dtype=np.float32)
    contador = float(tope)
    for i, p in enumerate(precip):
        if p > 0.0:
            contador = 0.0
        else:
            contador = min(contador + 1.0, float(tope))
        out[i] = contador
    return out


def construir_features_base(df: pd.DataFrame) -> pd.DataFrame:
    """
    Construye features estrictamente causales (observaciones <= t) y variables
    cíclicas/astronómicas determinísticas en el instante origen t.
    """
    # Verificar que no falte ninguna columna meteorológica permitida
    faltantes = [c for c in COLUMNAS_METEO_PERMITIDAS if c not in df.columns]
    if faltantes:
        raise ValueError(f"Faltan columnas meteorológicas requeridas: {faltantes}")

    m = df[COLUMNAS_METEO_PERMITIDAS]
    ra_t = calcular_ra_horario(m.index)
    ra_s = pd.Series(ra_t, index=m.index)

    feats: dict[str, np.ndarray | pd.Series] = {}

    # 1. Estado meteorológico actual en t
    for col in [
        "temp_c", "hr_pct", "rad_wm2", "viento_ms",
        "rafaga_kmh", "precip_mm", "vpd_kpa", "et0_mm_h", "wdel_pct",
    ]:
        feats[f"{col}_t"] = m[col].values

    dir_rad = np.deg2rad(m["dir_viento"].values)
    feats["dir_sin_t"] = np.sin(dir_rad)
    feats["dir_cos_t"] = np.cos(dir_rad)
    feats["ra_mj_t"] = ra_t

    # 2. Variables temporales cíclicas en t
    hora = m.index.hour.values
    doy = m.index.dayofyear.values
    feats["hora_sin_t"] = np.sin(2.0 * np.pi * hora / 24.0)
    feats["hora_cos_t"] = np.cos(2.0 * np.pi * hora / 24.0)
    feats["doy_sin_t"] = np.sin(2.0 * np.pi * doy / 365.25)
    feats["doy_cos_t"] = np.cos(2.0 * np.pi * doy / 365.25)

    # 3. Índice de claridad atmosférica reciente (nubosidad causal <= t)
    rad_sum = m["rad_mj"].rolling(24, min_periods=24).sum()
    ra_sum = ra_s.rolling(24, min_periods=24).sum()
    feats["kt_24h"] = np.clip(rad_sum / np.maximum(ra_sum, 1e-6), 0.0, 1.0).values

    # 4. Rezagos de corto y mediano plazo en t
    vars_lags = ["et0_mm_h", "wdel_pct", "temp_c", "hr_pct", "rad_wm2", "viento_ms", "vpd_kpa"]
    for col in vars_lags:
        s = m[col]
        for lag in (1, 3, 6, 12, 24):
            feats[f"{col}_lag{lag}"] = s.shift(lag).values

    # 5. Tendencias / deltas recientes en t
    vars_deltas = ["et0_mm_h", "wdel_pct", "temp_c", "hr_pct", "viento_ms"]
    for col in vars_deltas:
        s = m[col]
        for d in (1, 3, 24):
            feats[f"{col}_diff{d}"] = (s - s.shift(d)).values

    # 6. Estadísticos móviles causales hacia atrás
    vars_roll = ["et0_mm_h", "wdel_pct", "temp_c", "hr_pct", "viento_ms"]
    for col in vars_roll:
        s = m[col]
        for w in (6, 24):
            r = s.rolling(w, min_periods=w)
            feats[f"{col}_rmean{w}"] = r.mean().values
            feats[f"{col}_rstd{w}"] = r.std().values

    for col in ("temp_c", "rad_wm2", "viento_ms", "et0_mm_h", "wdel_pct"):
        feats[f"{col}_rmax24"] = m[col].rolling(24, min_periods=24).max().values

    for col in ("hr_pct", "temp_c"):
        feats[f"{col}_rmin24"] = m[col].rolling(24, min_periods=24).min().values

    # 7. Precipitación acumulada reciente y horas desde última lluvia
    p_s = m["precip_mm"]
    for w in (6, 24, 72):
        p_sum = p_s.rolling(w, min_periods=w).sum().values
        feats[f"precip_sum_{w}h"] = p_sum
    feats["llovio_24h"] = (feats["precip_sum_24h"] > 0.0).astype(np.float32)
    feats["horas_desde_lluvia"] = _horas_desde_ultima_lluvia(p_s.values, tope=168)

    X_base = pd.DataFrame(feats, index=m.index, dtype=np.float32)
    return X_base


def construir_features_horizonte(df: pd.DataFrame, h: int) -> pd.DataFrame:
    """
    Construye features alineadas específicamente al horizonte objetivo t+h:
    - Astronomía y calendario determinísticos en t+h (100% conocidos a futuro).
    - Mismo horario de los últimos 1, 2 y 3 días (t+h-24, t+h-48, t+h-72 <= t).
    """
    if not (1 <= h <= HORIZON):
        raise ValueError(f"Horizonte fuera de rango [1, {HORIZON}]: {h}")

    shift_1d = 24 - h
    shift_2d = 48 - h
    shift_3d = 72 - h
    assert shift_1d >= 0 and shift_2d >= 24 and shift_3d >= 48

    idx_target = df.index + pd.Timedelta(hours=h)
    ra_target = calcular_ra_horario(idx_target)

    hora_t = idx_target.hour.values
    doy_t = idx_target.dayofyear.values

    et0_1d = df["et0_mm_h"].shift(shift_1d).values
    et0_2d = df["et0_mm_h"].shift(shift_2d).values
    et0_3d = df["et0_mm_h"].shift(shift_3d).values

    wdel_1d = df["wdel_pct"].shift(shift_1d).values
    wdel_2d = df["wdel_pct"].shift(shift_2d).values
    wdel_3d = df["wdel_pct"].shift(shift_3d).values

    feats_h = {
        "ra_target": ra_target,
        "hora_target_sin": np.sin(2.0 * np.pi * hora_t / 24.0),
        "hora_target_cos": np.cos(2.0 * np.pi * hora_t / 24.0),
        "doy_target_sin": np.sin(2.0 * np.pi * doy_t / 365.25),
        "doy_target_cos": np.cos(2.0 * np.pi * doy_t / 365.25),
        "et0_same_h_1d": et0_1d,
        "et0_same_h_2d": et0_2d,
        "et0_same_h_3d": et0_3d,
        "et0_same_h_mean3d": (et0_1d + et0_2d + et0_3d) / 3.0,
        "wdel_same_h_1d": wdel_1d,
        "wdel_same_h_2d": wdel_2d,
        "wdel_same_h_3d": wdel_3d,
        "wdel_same_h_mean3d": (wdel_1d + wdel_2d + wdel_3d) / 3.0,
        "temp_same_h_1d": df["temp_c"].shift(shift_1d).values,
        "hr_same_h_1d": df["hr_pct"].shift(shift_1d).values,
        "rad_same_h_1d": df["rad_wm2"].shift(shift_1d).values,
        "viento_same_h_1d": df["viento_ms"].shift(shift_1d).values,
        "vpd_same_h_1d": df["vpd_kpa"].shift(shift_1d).values,
    }
    return pd.DataFrame(feats_h, index=df.index, dtype=np.float32)


def preparar_paquete_ml(df: pd.DataFrame, horizonte: int = HORIZON) -> dict:
    """
    Prepara matrices de features, targets multi-horizonte, baselines de persistencia 24h,
    máscaras de calidad y partición estricta sin data leakage entre train y test.
    """
    X_base = construir_features_base(df)
    X_por_h = {h: construir_features_horizonte(df, h) for h in range(1, horizonte + 1)}

    Y_et0 = np.column_stack([df["et0_mm_h"].shift(-h).values for h in range(1, horizonte + 1)]).astype(np.float32)
    Y_wdel = np.column_stack([df["wdel_pct"].shift(-h).values for h in range(1, horizonte + 1)]).astype(np.float32)

    # Baseline de persistencia estacional 24h: y_pred(t+h) = y(t+h-24)
    P_et0 = np.column_stack([df["et0_mm_h"].shift(24 - h).values for h in range(1, horizonte + 1)]).astype(np.float32)
    P_wdel = np.column_stack([df["wdel_pct"].shift(24 - h).values for h in range(1, horizonte + 1)]).astype(np.float32)

    # Máscara booleana de horas objetivo 100% medidas (no imputadas ni corregidas)
    hr_imp = df["hr_imputada"].astype(bool) if "hr_imputada" in df.columns else pd.Series(False, index=df.index)
    rad_cor = df["rad_corregida"].astype(bool) if "rad_corregida" in df.columns else pd.Series(False, index=df.index)
    es_limpia = ~(hr_imp | rad_cor)
    clean_targets = np.column_stack(
        [es_limpia.shift(-h).fillna(False).to_numpy(dtype=bool) for h in range(1, horizonte + 1)]
    )

    # Mes de cada hora objetivo t+h (para evaluar específicamente Temporada de Riego Oct-Mar)
    target_months = np.column_stack(
        [(df.index + pd.Timedelta(hours=h)).month.values for h in range(1, horizonte + 1)]
    )
    irrigation_season_targets = np.isin(target_months, [10, 11, 12, 1, 2, 3])

    # Validez de filas (lookback completo y targets completos)
    valid_base = ~X_base.isna().any(axis=1).values
    valid_h = np.ones(len(df), dtype=bool)
    for h in range(1, horizonte + 1):
        valid_h &= ~X_por_h[h].isna().any(axis=1).values
    valid_y = (~np.isnan(Y_et0).any(axis=1)) & (~np.isnan(Y_wdel).any(axis=1))
    valid_all = valid_base & valid_h & valid_y

    # Regla anti-leakage estricta en la frontera train -> test:
    # En train, tanto el origen t como el último target t+24 deben pertenecer a 'train'.
    split_s = df["split"]
    train_mask = valid_all & (split_s == "train").values & (split_s.shift(-horizonte) == "train").values
    test_mask = valid_all & (split_s == "test").values

    train_pos = np.where(train_mask)[0]
    test_pos = np.where(test_mask)[0]

    # Aserción dura de cero solapamiento de targets de train con test
    ultima_fecha_target_train = df.index[train_pos[-1]] + pd.Timedelta(hours=horizonte)
    primera_fecha_test = df.index[test_pos[0]]
    assert ultima_fecha_target_train < primera_fecha_test, (
        f"Data leakage detectado: último target de train ({ultima_fecha_target_train}) "
        f">= inicio de test ({primera_fecha_test})"
    )

    base_cols = list(X_base.columns)
    h_cols = list(X_por_h[1].columns)

    return {
        "index": df.index,
        "X_base": X_base.to_numpy(dtype=np.float32),
        "X_por_h": {h: X_por_h[h].to_numpy(dtype=np.float32) for h in range(1, horizonte + 1)},
        "base_cols": base_cols,
        "h_cols": h_cols,
        "feature_cols_directo": base_cols + h_cols,
        "feature_cols_unificado": base_cols + h_cols + ["horizonte_h"],
        "Y": {"et0_mm_h": Y_et0, "wdel_pct": Y_wdel},
        "Persistencia24h": {"et0_mm_h": P_et0, "wdel_pct": P_wdel},
        "clean_targets": clean_targets,
        "irrigation_season_targets": irrigation_season_targets,
        "train_pos": train_pos,
        "test_pos": test_pos,
        "horizonte": horizonte,
    }


def obtener_matriz_horizonte(paquete: dict, pos: np.ndarray, h: int) -> np.ndarray:
    """Construye la matriz de entrada X (n_muestras, n_features) para el horizonte específico h."""
    return np.hstack([paquete["X_base"][pos], paquete["X_por_h"][h][pos]])


def obtener_matriz_unificada(
    paquete: dict,
    pos: np.ndarray,
    target_col: str | None = None,
) -> tuple[np.ndarray, np.ndarray | None]:
    """
    Construye la matriz larga (n_muestras * 24, n_features + 1) apilando todos los
    horizontes h=1..24 e incorporando 'horizonte_h' como feature adicional.
    """
    H = paquete["horizonte"]
    n = len(pos)
    x_base_sub = paquete["X_base"][pos]

    bloques_x = []
    bloques_y = []
    for h in range(1, H + 1):
        h_col = np.full((n, 1), float(h), dtype=np.float32)
        bloques_x.append(np.hstack([x_base_sub, paquete["X_por_h"][h][pos], h_col]))
        if target_col is not None:
            bloques_y.append(paquete["Y"][target_col][pos, h - 1])

    X_long = np.vstack(bloques_x)
    y_long = np.concatenate(bloques_y) if target_col is not None else None
    return X_long, y_long


def aplicar_postprocesamiento(y_pred: np.ndarray, target_col: str) -> np.ndarray:
    """Aplica cotas físicas válidas según el target."""
    if target_col == "et0_mm_h":
        return np.clip(y_pred, 0.0, None)
    if target_col == "wdel_pct":
        return np.clip(y_pred, 1.0, 60.0)
    raise ValueError(f"Target desconocido: {target_col}")


if __name__ == "__main__":
    df_sim = cargar_dataset_simulado()
    paq = preparar_paquete_ml(df_sim)
    print("--- VERIFICACIÓN DE FEATURES SIN DATA LEAKAGE ---")
    print(f"Features base (en t):          {len(paq['base_cols'])}")
    print(f"Features alineadas (en t+h):   {len(paq['h_cols'])}")
    print(f"Total features (Directo 24m):  {len(paq['feature_cols_directo'])}")
    print(f"Total features (Unificado 1m): {len(paq['feature_cols_unificado'])}")
    tr, te = paq["train_pos"], paq["test_pos"]
    print(f"Orígenes TRAIN: {len(tr):5d} | {paq['index'][tr[0]]} -> {paq['index'][tr[-1]]}")
    print(f"Orígenes TEST:  {len(te):5d} | {paq['index'][te[0]]} -> {paq['index'][te[-1]]}")
    print("Aserción anti-leakage frontera TRAIN/TEST: OK")
