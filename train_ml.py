import json
import time
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.model_selection import TimeSeriesSplit
from xgboost import XGBRegressor

from features import (
    HORIZON,
    TARGETS,
    aplicar_postprocesamiento,
    cargar_dataset_simulado,
    obtener_matriz_horizonte,
    obtener_matriz_unificada,
    preparar_paquete_ml,
)

BASE_DIR = Path(__file__).resolve().parent
DATASETS_DIR = BASE_DIR / "datasets"
MODELS_DIR = BASE_DIR / "models"
REPORTS_DIR = BASE_DIR / "reports"

RANDOM_STATE = 42
CV_SPLITS = 5
CV_GAP = 48  # Doble del horizonte de 24h para evitar solapamiento entre folds


# ==============================================================================
# 1. WRAPPERS UNIFORMES PARA ESTRATEGIAS MULTI-HORIZONTE
# ==============================================================================
class ModeloDirecto24h:
    """Estrategia A: 24 modelos independientes especializados, uno por horizonte h=1..24."""

    def __init__(self, familia: str, target_col: str, horizonte: int = HORIZON):
        self.familia = familia
        self.target_col = target_col
        self.horizonte = horizonte
        self.modelos: dict[int, object] = {}

    def _crear_estimador(self, seed_offset: int):
        if self.familia == "xgboost":
            return XGBRegressor(
                n_estimators=180,
                learning_rate=0.05,
                max_depth=5,
                max_bin=128,
                min_child_weight=5,
                subsample=0.8,
                colsample_bytree=0.8,
                reg_alpha=0.1,
                reg_lambda=1.0,
                tree_method="hist",
                random_state=RANDOM_STATE + seed_offset,
                n_jobs=-1,
            )
        if self.familia == "histgbm":
            return HistGradientBoostingRegressor(
                max_iter=180,
                learning_rate=0.05,
                max_leaf_nodes=31,
                max_bins=128,
                min_samples_leaf=20,
                l2_regularization=1.0,
                early_stopping=True,
                n_iter_no_change=15,
                validation_fraction=0.1,
                random_state=RANDOM_STATE + seed_offset,
            )
        raise ValueError(f"Familia no soportada: {self.familia}")

    def fit(self, paquete: dict, pos: np.ndarray) -> "ModeloDirecto24h":
        self.modelos = {}
        y_mat = paquete["Y"][self.target_col]
        for h in range(1, self.horizonte + 1):
            X_h = obtener_matriz_horizonte(paquete, pos, h)
            y_h = y_mat[pos, h - 1]
            est = self._crear_estimador(seed_offset=h)
            est.fit(X_h, y_h)
            self.modelos[h] = est
        return self

    def predict(self, paquete: dict, pos: np.ndarray) -> np.ndarray:
        preds = np.empty((len(pos), self.horizonte), dtype=np.float32)
        for h in range(1, self.horizonte + 1):
            X_h = obtener_matriz_horizonte(paquete, pos, h)
            preds[:, h - 1] = self.modelos[h].predict(X_h)
        return aplicar_postprocesamiento(preds, self.target_col)


class ModeloUnificado24h:
    """Estrategia B: 1 modelo único en formato largo (t, h) con horizonte_h como feature."""

    def __init__(self, familia: str, target_col: str, horizonte: int = HORIZON):
        self.familia = familia
        self.target_col = target_col
        self.horizonte = horizonte
        self.modelo = None

    def _crear_estimador(self):
        if self.familia == "xgboost":
            return XGBRegressor(
                n_estimators=260,
                learning_rate=0.05,
                max_depth=6,
                max_bin=128,
                min_child_weight=10,
                subsample=0.8,
                colsample_bytree=0.8,
                reg_alpha=0.1,
                reg_lambda=1.0,
                tree_method="hist",
                random_state=RANDOM_STATE,
                n_jobs=-1,
            )
        if self.familia == "histgbm":
            return HistGradientBoostingRegressor(
                max_iter=260,
                learning_rate=0.05,
                max_leaf_nodes=63,
                max_bins=128,
                min_samples_leaf=30,
                l2_regularization=1.0,
                early_stopping=True,
                n_iter_no_change=15,
                validation_fraction=0.1,
                random_state=RANDOM_STATE,
            )
        raise ValueError(f"Familia no soportada: {self.familia}")

    def fit(self, paquete: dict, pos: np.ndarray) -> "ModeloUnificado24h":
        X_long, y_long = obtener_matriz_unificada(paquete, pos, target_col=self.target_col)
        self.modelo = self._crear_estimador()
        self.modelo.fit(X_long, y_long)
        return self

    def predict(self, paquete: dict, pos: np.ndarray) -> np.ndarray:
        n = len(pos)
        X_long, _ = obtener_matriz_unificada(paquete, pos, target_col=None)
        y_long_pred = self.modelo.predict(X_long).astype(np.float32)
        # Los bloques en obtener_matriz_unificada están apilados por horizonte h=1..24
        preds = y_long_pred.reshape(self.horizonte, n).T
        return aplicar_postprocesamiento(preds, self.target_col)


def fabricar_candidato(nombre: str, target_col: str):
    mapa = {
        "XGBoost_Directo_24m": lambda: ModeloDirecto24h("xgboost", target_col),
        "XGBoost_Unificado_1m": lambda: ModeloUnificado24h("xgboost", target_col),
        "HistGBM_Directo_24m": lambda: ModeloDirecto24h("histgbm", target_col),
        "HistGBM_Unificado_1m": lambda: ModeloUnificado24h("histgbm", target_col),
    }
    return mapa[nombre]()


# ==============================================================================
# 2. MÉTRICAS DE EVALUACIÓN (REGRESIÓN + RANKING WDEL PARA PASO 3)
# ==============================================================================
def calcular_metricas(y_true: np.ndarray, y_pred: np.ndarray, mask: np.ndarray | None = None) -> dict:
    if mask is not None:
        yt = y_true[mask]
        yp = y_pred[mask]
    else:
        yt = y_true.ravel()
        yp = y_pred.ravel()

    err = yp - yt
    mae = float(np.mean(np.abs(err)))
    rmse = float(np.sqrt(np.mean(err ** 2)))
    bias = float(np.mean(err))
    ss_res = float(np.sum(err ** 2))
    ss_tot = float(np.sum((yt - np.mean(yt)) ** 2))
    r2 = float(1.0 - ss_res / ss_tot) if ss_tot > 0 else 0.0
    return {"mae": mae, "rmse": rmse, "r2": r2, "bias": bias, "n": int(len(yt))}


def evaluar_ranking_wdel_diario(
    fechas_origen: pd.DatetimeIndex,
    y_true_wdel: np.ndarray,
    y_pred_wdel: np.ndarray,
    y_pers_wdel: np.ndarray,
    top_k: int = 2,
) -> dict:
    """
    Evalúa en orígenes diarios (00:00) durante temporada de riego (Oct-Mar)
    qué tan bien identifica el modelo las horas de menor WDEL del día:
    - Correlación de Spearman diaria entre curva real y predicha.
    - WDEL real promedio de las Top-K horas seleccionadas (ML vs Persistencia vs Oráculo vs 13:00/18:00).
    - Regret de WDEL respecto al oráculo perfecto.
    """
    es_medianoche = fechas_origen.hour == 0
    es_temporada = fechas_origen.month.isin([10, 11, 12, 1, 2, 3])
    idx_dias = np.where(es_medianoche & es_temporada)[0]

    spearman_ml, spearman_pers = [], []
    wdel_oraculo, wdel_ml, wdel_pers, wdel_trad = [], [], [], []
    aciertos_top_k_ml = []

    for i in idx_dias:
        yt = y_true_wdel[i]
        yp = y_pred_wdel[i]
        y0 = y_pers_wdel[i]

        r_ml, _ = spearmanr(yt, yp)
        r_p, _ = spearmanr(yt, y0)
        if not np.isnan(r_ml):
            spearman_ml.append(float(r_ml))
        if not np.isnan(r_p):
            spearman_pers.append(float(r_p))

        top_true = np.argsort(yt)[:top_k]
        top_ml = np.argsort(yp)[:top_k]
        top_pers = np.argsort(y0)[:top_k]

        wdel_oraculo.append(float(np.mean(yt[top_true])))
        wdel_ml.append(float(np.mean(yt[top_ml])))
        wdel_pers.append(float(np.mean(yt[top_pers])))
        # Desde 00:00, h=13 (índice 12) es 13:00 y h=18 (índice 17) es 18:00
        wdel_trad.append(float(np.mean([yt[12], yt[17]])))
        aciertos_top_k_ml.append(len(set(top_true).intersection(set(top_ml))) / top_k)

    mean_orac = float(np.mean(wdel_oraculo))
    mean_ml = float(np.mean(wdel_ml))
    mean_pers = float(np.mean(wdel_pers))
    mean_trad = float(np.mean(wdel_trad))

    return {
        "n_dias_temporada_riego": int(len(idx_dias)),
        "spearman_medio_ml": float(np.mean(spearman_ml)),
        "spearman_medio_persistencia": float(np.mean(spearman_pers)),
        "top_k": top_k,
        "wdel_real_oraculo_pct": mean_orac,
        "wdel_real_ml_pct": mean_ml,
        "wdel_real_persistencia_pct": mean_pers,
        "wdel_real_tradicional_13_18_pct": mean_trad,
        "regret_ml_vs_oraculo_pp": mean_ml - mean_orac,
        "regret_persistencia_vs_oraculo_pp": mean_pers - mean_orac,
        "ahorro_wdel_ml_vs_tradicional_pp": mean_trad - mean_ml,
        "coincidencia_exacta_top_k_pct": float(np.mean(aciertos_top_k_ml) * 100.0),
    }


# ==============================================================================
# 3. VALIDACIÓN TEMPORAL INTERNA EN TRAIN Y SELECCIÓN AUTOMÁTICA
# ==============================================================================
def ejecutar_cv_y_seleccion(paquete: dict, target_col: str) -> tuple[str, dict]:
    """
    Evalúa Persistencia 24h y los 4 candidatos ML mediante TimeSeriesSplit(n_splits=5, gap=48)
    estrictamente dentro de 'train'. Selecciona automáticamente el candidato ML con menor
    RMSE promedio (desempate por MAE).
    """
    train_pos = paquete["train_pos"]
    y_mat = paquete["Y"][target_col]
    p_mat = paquete["Persistencia24h"][target_col]

    tscv = TimeSeriesSplit(n_splits=CV_SPLITS, gap=CV_GAP)
    candidatos = [
        "XGBoost_Directo_24m",
        "XGBoost_Unificado_1m",
        "HistGBM_Directo_24m",
        "HistGBM_Unificado_1m",
    ]

    resumen_cv: dict[str, dict] = {}
    print(f"\n================ VALIDACIÓN INTERNA EN TRAIN: {target_col} ================")
    print(f"Folds: {CV_SPLITS} | Gap/embargo: {CV_GAP}h | Orígenes train totales: {len(train_pos)}")

    # 1. Evaluar Baseline de Persistencia 24h en los mismos folds
    maes_p, rmses_p, r2s_p = [], [], []
    for _, val_idx in tscv.split(train_pos):
        val_pos = train_pos[val_idx]
        m = calcular_metricas(y_mat[val_pos], p_mat[val_pos])
        maes_p.append(m["mae"])
        rmses_p.append(m["rmse"])
        r2s_p.append(m["r2"])
    resumen_cv["Persistencia_24h"] = {
        "rmse_mean": float(np.mean(rmses_p)),
        "rmse_std": float(np.std(rmses_p)),
        "mae_mean": float(np.mean(maes_p)),
        "mae_std": float(np.std(maes_p)),
        "r2_mean": float(np.mean(r2s_p)),
        "tiempo_s": 0.0,
    }
    print(
        f"  {'Persistencia_24h':22s} | RMSE={resumen_cv['Persistencia_24h']['rmse_mean']:.4f} "
        f"(±{resumen_cv['Persistencia_24h']['rmse_std']:.4f}) | "
        f"MAE={resumen_cv['Persistencia_24h']['mae_mean']:.4f} | "
        f"R²={resumen_cv['Persistencia_24h']['r2_mean']:.4f}"
    )

    # 2. Evaluar los 4 candidatos ML (ambas familias x ambas estrategias)
    for nombre in candidatos:
        t0 = time.perf_counter()
        maes, rmses, r2s = [], [], []
        for tr_idx, val_idx in tscv.split(train_pos):
            tr_pos = train_pos[tr_idx]
            val_pos = train_pos[val_idx]
            # Verificación dura de embargo dentro de cada fold
            assert val_pos[0] - tr_pos[-1] >= CV_GAP

            modelo = fabricar_candidato(nombre, target_col)
            modelo.fit(paquete, tr_pos)
            y_pred = modelo.predict(paquete, val_pos)

            m = calcular_metricas(y_mat[val_pos], y_pred)
            maes.append(m["mae"])
            rmses.append(m["rmse"])
            r2s.append(m["r2"])

        dur = time.perf_counter() - t0
        resumen_cv[nombre] = {
            "rmse_mean": float(np.mean(rmses)),
            "rmse_std": float(np.std(rmses)),
            "mae_mean": float(np.mean(maes)),
            "mae_std": float(np.std(maes)),
            "r2_mean": float(np.mean(r2s)),
            "tiempo_s": float(dur),
        }
        print(
            f"  {nombre:22s} | RMSE={resumen_cv[nombre]['rmse_mean']:.4f} "
            f"(±{resumen_cv[nombre]['rmse_std']:.4f}) | "
            f"MAE={resumen_cv[nombre]['mae_mean']:.4f} | "
            f"R²={resumen_cv[nombre]['r2_mean']:.4f} | {dur:5.1f}s"
        )

    ganador = min(
        candidatos,
        key=lambda c: (resumen_cv[c]["rmse_mean"], resumen_cv[c]["mae_mean"]),
    )
    mejora_rmse = (
        1.0 - resumen_cv[ganador]["rmse_mean"] / resumen_cv["Persistencia_24h"]["rmse_mean"]
    ) * 100.0
    print(f"--> GANADOR AUTOMÁTICO ({target_col}): {ganador} (mejora RMSE CV vs Persistencia: {mejora_rmse:+.1f}%)")
    return ganador, resumen_cv


# ==============================================================================
# 4. GRÁFICOS DIAGNÓSTICOS
# ==============================================================================
def generar_graficos(
    cv_resultados: dict,
    ganadores: dict,
    eval_test: dict,
    fechas_test: pd.DatetimeIndex,
    y_true_dict: dict,
    y_pred_dict: dict,
    y_pers_dict: dict,
    ranking_wdel: dict,
) -> None:
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    # Gráfico 1: Comparativa CV interna en TRAIN (RMSE)
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    etiquetas_map = {
        "et0_mm_h": "ET0 (mm/h)",
        "wdel_pct": "WDEL (%)",
    }
    for ax, target in zip(axes, TARGETS):
        res = cv_resultados[target]
        nombres = list(res.keys())
        rmses = [res[n]["rmse_mean"] for n in nombres]
        stds = [res[n]["rmse_std"] for n in nombres]
        colores = [
            "#999999" if n == "Persistencia_24h"
            else ("#1b9e77" if n == ganadores[target] else "#4c72b0")
            for n in nombres
        ]
        bars = ax.barh(nombres, rmses, xerr=stds, color=colores, alpha=0.9, capsize=4)
        ax.invert_yaxis()
        ax.set_xlabel("RMSE promedio CV (5 folds, gap=48h)")
        ax.set_title(f"Selección interna en TRAIN — {etiquetas_map[target]}")
        ax.grid(axis="x", linestyle="--", alpha=0.4)
        for bar, val in zip(bars, rmses):
            ax.text(val, bar.get_y() + bar.get_height() / 2, f" {val:.4f}", va="center", fontsize=8)
    fig.tight_layout()
    fig.savefig(REPORTS_DIR / "paso2_comparativa_cv_train.png", dpi=150)
    plt.close(fig)

    # Gráfico 2: Degradación del error (MAE y RMSE) por horizonte h=1..24 en TEST
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    hs = np.arange(1, HORIZON + 1)
    for ax, target in zip(axes, TARGETS):
        por_h = eval_test[target]["por_horizonte"]
        rmse_ml = [por_h[str(h)]["ml"]["rmse"] for h in hs]
        mae_ml = [por_h[str(h)]["ml"]["mae"] for h in hs]
        rmse_p = [por_h[str(h)]["persistencia"]["rmse"] for h in hs]
        mae_p = [por_h[str(h)]["persistencia"]["mae"] for h in hs]

        ax.plot(hs, rmse_p, "--", color="#888888", label="Persistencia 24h (RMSE)")
        ax.plot(hs, mae_p, ":", color="#888888", label="Persistencia 24h (MAE)")
        ax.plot(hs, rmse_ml, "-o", markersize=4, color="#1b9e77", label=f"{ganadores[target]} (RMSE)")
        ax.plot(hs, mae_ml, "-s", markersize=4, color="#2b5c8f", label=f"{ganadores[target]} (MAE)")
        ax.set_xticks([1, 3, 6, 9, 12, 15, 18, 21, 24])
        ax.set_xlabel("Horizonte de predicción h (horas)")
        ax.set_ylabel(etiquetas_map[target])
        ax.set_title(f"Error por horizonte en TEST — {etiquetas_map[target]}")
        ax.grid(True, linestyle="--", alpha=0.4)
        ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(REPORTS_DIR / "paso2_error_por_horizonte_test.png", dpi=150)
    plt.close(fig)

    # Gráfico 3: Ejemplo visual de predicción 24h en un día típico de verano en TEST (15-01-2026 00:00)
    fecha_objetivo = pd.Timestamp("2026-01-15 00:00:00")
    pos_ej = int(np.argmin(np.abs(fechas_test - fecha_objetivo)))
    fecha_ej = fechas_test[pos_ej]
    horas_fut = np.arange(1, HORIZON + 1)

    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))
    for ax, target in zip(axes, TARGETS):
        ax.plot(horas_fut, y_true_dict[target][pos_ej], "-k", linewidth=2, label="Real observado")
        ax.plot(horas_fut, y_pred_dict[target][pos_ej], "-o", markersize=4, color="#1b9e77", label=f"ML ({ganadores[target]})")
        ax.plot(horas_fut, y_pers_dict[target][pos_ej], "--", color="#999999", label="Persistencia 24h")
        ax.set_xticks([1, 4, 8, 12, 16, 20, 24])
        ax.set_xlabel("Hora futura t+h (desde 00:00)")
        ax.set_ylabel(etiquetas_map[target])
        ax.set_title(f"Curva 24h ({fecha_ej.strftime('%Y-%m-%d')}) — {etiquetas_map[target]}")
        ax.grid(True, linestyle="--", alpha=0.4)
        ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(REPORTS_DIR / "paso2_ejemplo_verano_test.png", dpi=150)
    plt.close(fig)

    # Gráfico 4: Calidad de decisión WDEL en Temporada de Riego (TEST)
    fig, ax = plt.subplots(figsize=(8, 4.8))
    categorias = [
        "Oráculo\n(Top-2 reales)",
        f"ML Ganador\n({ganadores['wdel_pct']})",
        "Persistencia 24h\n(Top-2 ayer)",
        "Tradicional\n(13:00 y 18:00)",
    ]
    valores = [
        ranking_wdel["wdel_real_oraculo_pct"],
        ranking_wdel["wdel_real_ml_pct"],
        ranking_wdel["wdel_real_persistencia_pct"],
        ranking_wdel["wdel_real_tradicional_13_18_pct"],
    ]
    colores = ["#2ca02c", "#1b9e77", "#7f7f7f", "#d62728"]
    bars = ax.bar(categorias, valores, color=colores, alpha=0.9, width=0.55)
    ax.set_ylabel("WDEL real promedio en las 2 horas elegidas (%)")
    ax.set_title(
        f"Selección diaria Top-2 horas de riego en TEST (Oct-Mar, n={ranking_wdel['n_dias_temporada_riego']} días)\n"
        f"Spearman diario ML={ranking_wdel['spearman_medio_ml']:.3f} | "
        f"Regret vs Oráculo={ranking_wdel['regret_ml_vs_oraculo_pp']:+.2f} pp"
    )
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    for bar, val in zip(bars, valores):
        ax.text(bar.get_x() + bar.get_width() / 2, val + 0.25, f"{val:.2f}%", ha="center", fontweight="bold")
    ax.set_ylim(0, max(valores) * 1.18)
    fig.tight_layout()
    fig.savefig(REPORTS_DIR / "paso2_ranking_wdel_verano.png", dpi=150)
    plt.close(fig)


# ==============================================================================
# 5. PIPELINE PRINCIPAL DEL PASO 2
# ==============================================================================
def main():
    t_inicio = time.perf_counter()
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    DATASETS_DIR.mkdir(parents=True, exist_ok=True)

    df = cargar_dataset_simulado()
    paquete = preparar_paquete_ml(df, horizonte=HORIZON)

    train_pos = paquete["train_pos"]
    test_pos = paquete["test_pos"]
    fechas_test = paquete["index"][test_pos]

    print("--- CONFIGURACIÓN DE DATOS PASO 2 (CERO DATA LEAKAGE) ---")
    print(f"Features Directo (24m):   {len(paquete['feature_cols_directo'])}")
    print(f"Features Unificado (1m):  {len(paquete['feature_cols_unificado'])}")
    print(f"Orígenes TRAIN:           {len(train_pos)} ({paquete['index'][train_pos[0]]} -> {paquete['index'][train_pos[-1]]})")
    print(f"Orígenes TEST:            {len(test_pos)} ({fechas_test[0]} -> {fechas_test[-1]})")

    cv_resultados = {}
    ganadores = {}
    modelos_finales = {}
    y_true_test = {}
    y_pred_test = {}
    y_pers_test = {}
    eval_test = {}

    mask_clean_test = paquete["clean_targets"][test_pos]
    mask_riego_test = paquete["irrigation_season_targets"][test_pos]

    for target_col in TARGETS:
        # 1) Validación temporal interna y selección automática dentro de TRAIN
        ganador, res_cv = ejecutar_cv_y_seleccion(paquete, target_col)
        cv_resultados[target_col] = res_cv
        ganadores[target_col] = ganador

        # 2) Reentrenar SOLO el modelo ganador en el 100% de TRAIN
        print(f"\nReentrenando ganador ({ganador}) en 100% de TRAIN ({len(train_pos)} orígenes)...")
        t_fit = time.perf_counter()
        modelo_final = fabricar_candidato(ganador, target_col)
        modelo_final.fit(paquete, train_pos)
        fit_s = time.perf_counter() - t_fit
        modelos_finales[target_col] = modelo_final

        ruta_modelo = MODELS_DIR / f"modelo_{'et0' if target_col == 'et0_mm_h' else 'wdel'}.joblib"
        joblib.dump(modelo_final, ruta_modelo, compress=3)
        print(f"Modelo guardado en {ruta_modelo} ({ruta_modelo.stat().st_size / 1e6:.2f} MB, fit={fit_s:.1f}s)")

        # 3) Evaluación única y final en TEST (fuera de muestra)
        yt = paquete["Y"][target_col][test_pos]
        yp = modelo_final.predict(paquete, test_pos)
        y0 = paquete["Persistencia24h"][target_col][test_pos]

        y_true_test[target_col] = yt
        y_pred_test[target_col] = yp
        y_pers_test[target_col] = y0

        m_global_ml = calcular_metricas(yt, yp)
        m_global_p = calcular_metricas(yt, y0)
        m_riego_ml = calcular_metricas(yt, yp, mask=mask_riego_test)
        m_riego_p = calcular_metricas(yt, y0, mask=mask_riego_test)
        m_clean_ml = calcular_metricas(yt, yp, mask=mask_clean_test)
        m_clean_p = calcular_metricas(yt, y0, mask=mask_clean_test)

        por_horizonte = {}
        for h in range(1, HORIZON + 1):
            por_horizonte[str(h)] = {
                "ml": calcular_metricas(yt[:, h - 1], yp[:, h - 1]),
                "persistencia": calcular_metricas(yt[:, h - 1], y0[:, h - 1]),
            }

        mejora_rmse_global = (1.0 - m_global_ml["rmse"] / m_global_p["rmse"]) * 100.0
        mejora_mae_global = (1.0 - m_global_ml["mae"] / m_global_p["mae"]) * 100.0
        mejora_rmse_riego = (1.0 - m_riego_ml["rmse"] / m_riego_p["rmse"]) * 100.0

        eval_test[target_col] = {
            "ganador": ganador,
            "global_ml": m_global_ml,
            "global_persistencia": m_global_p,
            "mejora_global_rmse_pct": float(mejora_rmse_global),
            "mejora_global_mae_pct": float(mejora_mae_global),
            "temporada_riego_ml": m_riego_ml,
            "temporada_riego_persistencia": m_riego_p,
            "mejora_riego_rmse_pct": float(mejora_rmse_riego),
            "solo_horas_medidas_ml": m_clean_ml,
            "solo_horas_medidas_persistencia": m_clean_p,
            "por_horizonte": por_horizonte,
        }

        print(f"\n================ EVALUACIÓN FINAL EN TEST: {target_col} ================")
        print(
            f"  GLOBAL ({m_global_ml['n']} pts)       | "
            f"ML: MAE={m_global_ml['mae']:.4f}, RMSE={m_global_ml['rmse']:.4f}, R²={m_global_ml['r2']:.4f}, Bias={m_global_ml['bias']:+.4f}"
        )
        print(
            f"  GLOBAL Persistencia      | "
            f"MAE={m_global_p['mae']:.4f}, RMSE={m_global_p['rmse']:.4f}, R²={m_global_p['r2']:.4f} "
            f"| Mejora ML: MAE {mejora_mae_global:+.1f}%, RMSE {mejora_rmse_global:+.1f}%"
        )
        print(
            f"  TEMP. RIEGO (Oct-Mar)    | "
            f"ML: MAE={m_riego_ml['mae']:.4f}, RMSE={m_riego_ml['rmse']:.4f}, R²={m_riego_ml['r2']:.4f}, Bias={m_riego_ml['bias']:+.4f} "
            f"(RMSE vs Pers: {mejora_rmse_riego:+.1f}%)"
        )
        print(
            f"  SOLO HORAS MEDIDAS (100%)| "
            f"ML: MAE={m_clean_ml['mae']:.4f}, RMSE={m_clean_ml['rmse']:.4f}, R²={m_clean_ml['r2']:.4f}"
        )
        print("  Desglose por horizonte (RMSE ML vs Persistencia):")
        for h in (1, 3, 6, 12, 18, 24):
            mh = por_horizonte[str(h)]
            print(
                f"    h={h:2d}h | ML: MAE={mh['ml']['mae']:.4f}, RMSE={mh['ml']['rmse']:.4f}, R²={mh['ml']['r2']:.4f} "
                f"| Pers: RMSE={mh['persistencia']['rmse']:.4f}"
            )

    # 4) Métrica de ranking horario WDEL (puente directo al Paso 3)
    ranking_wdel = evaluar_ranking_wdel_diario(
        fechas_test,
        y_true_test["wdel_pct"],
        y_pred_test["wdel_pct"],
        y_pers_test["wdel_pct"],
        top_k=2,
    )
    print("\n================ CALIDAD DE RANKING WDEL EN TEST (OCT-MAR) ================")
    print(f"Días evaluados (00:00):          {ranking_wdel['n_dias_temporada_riego']}")
    print(f"Spearman diario promedio (ML):   {ranking_wdel['spearman_medio_ml']:.4f} (Persistencia: {ranking_wdel['spearman_medio_persistencia']:.4f})")
    print(f"WDEL real Top-2 Oráculo:         {ranking_wdel['wdel_real_oraculo_pct']:.2f}%")
    print(f"WDEL real Top-2 ML ganador:      {ranking_wdel['wdel_real_ml_pct']:.2f}% (Regret: {ranking_wdel['regret_ml_vs_oraculo_pp']:+.2f} pp)")
    print(f"WDEL real Top-2 Persistencia:    {ranking_wdel['wdel_real_persistencia_pct']:.2f}% (Regret: {ranking_wdel['regret_persistencia_vs_oraculo_pp']:+.2f} pp)")
    print(f"WDEL real Tradicional (13h/18h): {ranking_wdel['wdel_real_tradicional_13_18_pct']:.2f}% (Ahorro potencial ML: {ranking_wdel['ahorro_wdel_ml_vs_tradicional_pp']:.2f} pp)")

    # 5) Exportar predicciones de TEST para Pasos 3 y 4
    cols_et0 = [f"et0_pred_h{h}" for h in range(1, HORIZON + 1)]
    cols_wdel = [f"wdel_pred_h{h}" for h in range(1, HORIZON + 1)]
    df_preds = pd.DataFrame(
        np.hstack([y_pred_test["et0_mm_h"], y_pred_test["wdel_pct"]]),
        index=fechas_test,
        columns=cols_et0 + cols_wdel,
    )
    df_preds.index.name = "fecha_origen"
    ruta_preds = DATASETS_DIR / "predicciones_ml_test.csv"
    df_preds.to_csv(ruta_preds, encoding="utf-8", float_format="%.6f")
    print(f"\nPredicciones de TEST guardadas en: {ruta_preds} ({df_preds.shape})")

    # 6) Guardar metadata y métricas en JSON + generar gráficos diagnósticos
    metadata = {
        "horizonte_h": HORIZON,
        "cv_splits": CV_SPLITS,
        "cv_gap_h": CV_GAP,
        "random_state": RANDOM_STATE,
        "train_origenes": int(len(train_pos)),
        "train_inicio": str(paquete["index"][train_pos[0]]),
        "train_fin": str(paquete["index"][train_pos[-1]]),
        "test_origenes": int(len(test_pos)),
        "test_inicio": str(fechas_test[0]),
        "test_fin": str(fechas_test[-1]),
        "ganadores": ganadores,
        "n_features_directo": len(paquete["feature_cols_directo"]),
        "n_features_unificado": len(paquete["feature_cols_unificado"]),
        "feature_cols_directo": paquete["feature_cols_directo"],
        "feature_cols_unificado": paquete["feature_cols_unificado"],
    }
    (MODELS_DIR / "metadata_modelos.json").write_text(json.dumps(metadata, indent=2, ensure_ascii=False), encoding="utf-8")

    reporte_completo = {
        "metadata": {k: v for k, v in metadata.items() if not k.startswith("feature_cols_")},
        "cv_interna_train": cv_resultados,
        "evaluacion_test": eval_test,
        "ranking_wdel_test_temporada_riego": ranking_wdel,
        "tiempo_total_s": float(time.perf_counter() - t_inicio),
    }
    (REPORTS_DIR / "metricas_paso2_ml.json").write_text(
        json.dumps(reporte_completo, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    generar_graficos(
        cv_resultados,
        ganadores,
        eval_test,
        fechas_test,
        y_true_test,
        y_pred_test,
        y_pers_test,
        ranking_wdel,
    )
    print(f"Gráficos y métricas guardados en: {REPORTS_DIR}")
    print(f"Tiempo total de ejecución: {time.perf_counter() - t_inicio:.1f}s")


if __name__ == "__main__":
    main()
