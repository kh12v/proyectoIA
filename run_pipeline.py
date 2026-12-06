"""
Flujo Continuo Completo — Optimización de Riego Agrícola con IA (Estación Chumulco)
Ejecutar con un solo comando:
    python run_pipeline.py
Opcionalmente, especificar humedad actual del suelo para la recomendación de mañana:
    python run_pipeline.py --suelo 141.0
"""
import argparse
import json
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import numpy as np
import pandas as pd

from datos import S_MAX, S_MIN, S_UMBRAL, preparar_datos, simular_balance_suelo
from modelo_ml import HORIZONTE, entrenar_y_predecir
from planificador import (
    S_SEGURIDAD,
    S_TECHO,
    generar_recomendacion_riego,
    simular_lazo_cerrado_test,
)

BASE_DIR = Path(__file__).resolve().parent
REPORTS_DIR = BASE_DIR / "reports"


def calcular_resumen(sim: pd.DataFrame, sim_nr: pd.DataFrame, sim_base: pd.DataFrame, mask: np.ndarray) -> dict:
    sub, sub_nr, sub_b = sim.loc[mask], sim_nr.loc[mask], sim_base.loc[mask]
    bombeo = float(sub["riego_bruto_mm"].sum())
    bombeo_b = float(sub_b["riego_bruto_mm"].sum())
    wdel_mm = float(sub["perdida_wdel_mm"].sum())
    ev = sub["riego_bruto_mm"].values
    ev_pos = ev[ev > 0]
    return {
        "agua_bombeada_mm": round(bombeo, 1),
        "volumen_m3_ha": round(bombeo * 10.0, 0),
        "ahorro_pct": round(((bombeo_b - bombeo) / bombeo_b * 100.0) if bombeo_b > 0 else 0.0, 1),
        "perdida_wdel_mm": round(wdel_mm, 1),
        "perdida_wdel_pct": round((wdel_mm / bombeo * 100.0) if bombeo > 0 else 0.0, 1),
        "percolacion_extra_mm": round(float((sub["percolacion_mm"] - sub_nr["percolacion_mm"]).sum()), 1),
        "horas_estres": int(sub["en_estres"].sum()),
        "suelo_min_mm": round(float(sub["suelo_mm"].min()), 1),
        "suelo_final_mm": round(float(sub["suelo_mm"].iloc[-1]), 1),
        "horas_bomba": int(len(ev_pos)),
        "micro_riegos": int(np.sum(ev_pos < 1.0 - 1e-5)),
    }


def generar_graficos(df_test, met_ml, sim_base, sim_ia, sim_nr, res_temp, res_full) -> None:
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    hs = np.arange(1, HORIZONTE + 1)

    # 1. Desempeño de XGBoost por horizonte (ET0 y WDEL)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    axes[0].plot(hs, met_ml["et0_pers_rmse_por_h"], "--", color="#888", label="Persistencia 24h")
    axes[0].plot(hs, met_ml["et0_rmse_por_h"], "-o", markersize=4, color="#1b9e77", label="XGBoost (24h)")
    axes[0].set_title(f"ET0 en TEST (R² = {met_ml['et0_ml']['r2']:.3f})")
    axes[0].set_xlabel("Horizonte h (horas)")
    axes[0].set_ylabel("RMSE (mm/h)")
    axes[0].grid(True, linestyle="--", alpha=0.4)
    axes[0].legend()

    axes[1].plot(hs, met_ml["wdel_pers_rmse_por_h"], "--", color="#888", label="Persistencia 24h")
    axes[1].plot(hs, met_ml["wdel_rmse_por_h"], "-o", markersize=4, color="#2b8cbe", label="XGBoost (24h)")
    axes[1].set_title(f"WDEL en TEST (R² = {met_ml['wdel_ml']['r2']:.3f})")
    axes[1].set_xlabel("Horizonte h (horas)")
    axes[1].set_ylabel("RMSE (%)")
    axes[1].grid(True, linestyle="--", alpha=0.4)
    axes[1].legend()

    fig.suptitle("Fase 1: Precisión Predictiva de XGBoost a 24 Horas (TEST)", fontweight="bold")
    fig.tight_layout()
    fig.savefig(REPORTS_DIR / "1_prediccion_ml_test.png", dpi=150)
    plt.close(fig)

    # 2. Comparativa de riego (barras + evolución del suelo S(t))
    fig, (ax_b, ax_s) = plt.subplots(2, 1, figsize=(13, 8))
    claves = ["agua_bombeada_mm", "perdida_wdel_mm", "percolacion_extra_mm", "horas_estres"]
    labels = ["Agua bombeada\n(mm)", "Pérdida WDEL\n(mm)", "Percolación extra\n(mm)", "Horas de estrés\n(h)"]
    x = np.arange(len(claves))
    w = 0.35
    vals_b = [res_full["Baseline_Tradicional"][k] for k in claves]
    vals_ia = [res_full["Sistema_IA"][k] for k in claves]

    b1 = ax_b.bar(x - w / 2, vals_b, w, color="#d62728", alpha=0.85, label="Agricultor Tradicional (13h/18h)")
    b2 = ax_b.bar(x + w / 2, vals_ia, w, color="#1b9e77", alpha=0.9, label="Sistema IA (XGBoost + Heurística)")
    ax_b.set_xticks(x)
    ax_b.set_xticklabels(labels)
    ax_b.set_title("Fase 2: Impacto Global en TEST Completo (Oct 2025 – Nov 2026)", fontweight="bold")
    ax_b.grid(axis="y", linestyle="--", alpha=0.4)
    ax_b.legend()
    for bars in (b1, b2):
        for bar in bars:
            v = bar.get_height()
            ax_b.text(bar.get_x() + bar.get_width() / 2, v + max(vals_b) * 0.02, f"{v:.1f}", ha="center", fontsize=8.5)
    ax_b.set_ylim(0, max(vals_b) * 1.16)

    ax_s.plot(df_test.index, sim_nr["suelo_mm"], ":", color="#999", linewidth=1.2, label="Sin Riego")
    ax_s.plot(df_test.index, sim_base["suelo_mm"], color="#d62728", linewidth=1.3, alpha=0.85, label="Tradicional")
    ax_s.plot(df_test.index, sim_ia["suelo_mm"], color="#1b9e77", linewidth=1.8, label="Sistema IA")
    ax_s.axhline(S_UMBRAL, color="#e31a1c", linestyle="--", linewidth=1.1, label=f"Umbral estrés ({S_UMBRAL:.0f} mm)")
    ax_s.axhline(S_SEGURIDAD, color="#2ca02c", linestyle="--", linewidth=0.9, label=f"Seguridad IA ({S_SEGURIDAD:.0f} mm)")
    ax_s.axhline(S_TECHO, color="#2b8cbe", linestyle=":", linewidth=0.9, label=f"Techo IA ({S_TECHO:.0f} mm)")
    ax_s.axhspan(S_MIN, S_UMBRAL, color="#ffcccc", alpha=0.25)
    ax_s.set_ylabel("Humedad del suelo (mm)")
    ax_s.set_ylim(88, 185)
    ax_s.grid(True, linestyle="--", alpha=0.35)
    ax_s.xaxis.set_major_locator(mdates.MonthLocator(interval=2))
    ax_s.xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))
    ax_s.legend(loc="lower left", ncol=3, fontsize=8)
    ax_s.set_title("Evolución de la Humedad del Suelo S(t) en TEST", fontweight="bold")

    fig.tight_layout()
    fig.savefig(REPORTS_DIR / "2_comparativa_riego_test.png", dpi=150)
    plt.close(fig)

    # 3. Distribución horaria de riegos vs WDEL real
    fig, ax1 = plt.subplots(figsize=(11, 4.6))
    horas = np.arange(24)
    r_trad = sim_base.groupby(df_test.index.hour)["riego_bruto_mm"].sum().reindex(horas, fill_value=0.0)
    r_ia = sim_ia.groupby(df_test.index.hour)["riego_bruto_mm"].sum().reindex(horas, fill_value=0.0)
    mask_oct_mar = df_test.index.month.isin([10, 11, 12, 1, 2, 3])
    wdel_h = df_test.loc[mask_oct_mar].groupby(df_test.loc[mask_oct_mar].index.hour)["wdel_pct"].mean().reindex(horas)

    ax1.bar(horas - 0.18, r_trad.values, width=0.36, color="#d62728", alpha=0.75, label="Tradicional (mm acum.)")
    ax1.bar(horas + 0.18, r_ia.values, width=0.36, color="#1b9e77", alpha=0.9, label="Sistema IA (mm acum.)")
    ax1.set_xticks(horas)
    ax1.set_xlabel("Hora del día (UTC-4)")
    ax1.set_ylabel("Agua bombeada acumulada (mm)")
    ax1.grid(axis="y", linestyle="--", alpha=0.35)

    ax2 = ax1.twinx()
    ax2.plot(horas, wdel_h.values, "-o", color="#2b5c8f", linewidth=2, markersize=4, label="WDEL real medio Oct–Mar (%)")
    ax2.set_ylabel("WDEL promedio real (%)", color="#2b5c8f")

    h1, l1 = ax1.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax1.legend(h1 + h2, l1 + l2, loc="upper left", fontsize=8.5)
    ax1.set_title("Horarios Elegidos por la IA vs. Tradicional y Curva Real de Pérdida WDEL", fontweight="bold")
    fig.tight_layout()
    fig.savefig(REPORTS_DIR / "3_horarios_riego_vs_wdel.png", dpi=150)
    plt.close(fig)


def imprimir_bloque_recomendacion(rec: dict) -> None:
    print("\n================ RECOMENDACIÓN DE RIEGO (PRÓXIMAS 24 HORAS) ================")
    print(f"Fecha base de consulta:         {rec['fecha_base']} (UTC-4)")
    print(f"Humedad actual del suelo:       {rec['humedad_actual_mm']:.1f} mm (Umbral estrés: {S_UMBRAL:.0f} mm | Seguridad: {S_SEGURIDAD:.0f} mm)")
    print(f"Demanda proyectada 24h (ETc):   {rec['demanda_etc_24h_mm']:.2f} mm")
    print(f"Suelo proyectado sin riego:     {rec['suelo_proyectado_sin_riego_mm']:.1f} mm")

    if not rec["debe_regar"]:
        print("\n>>> ACCIÓN RECOMENDADA: NO REGAR HOY (0.0 mm)")
        print("    Motivo: La humedad del suelo se mantendrá por encima del margen de seguridad.")
    else:
        ahorro_wdel = max(0.0, rec["wdel_referencia_13h_pct"] - rec["wdel_estimado_pct"])
        print(f"\n>>> ACCIÓN RECOMENDADA: REGAR {rec['total_regar_mm']:.2f} mm ({rec['total_regar_m3_ha']:.1f} m³/ha)")
        print(f"    Pérdida WDEL estimada: {rec['wdel_estimado_pct']:.1f}% (vs. {rec['wdel_referencia_13h_pct']:.1f}% a las 13:00 -> ahorro {ahorro_wdel:.1f} pp)")
        print("    Detalle de horario(s) óptimo(s):")
        for ev in rec["eventos"]:
            print(
                f"      - {ev['fecha_hora']} | Aplicar {ev['lamina_mm']:.2f} mm "
                f"({ev['volumen_m3_ha']:.1f} m³/ha) | WDEL estimado: {ev['wdel_estimado_pct']:.1f}%"
            )
    print("============================================================================")


def main() -> None:
    parser = argparse.ArgumentParser(description="Pipeline continuo de optimización de riego con IA.")
    parser.add_argument("--suelo", type=float, default=None, help="Humedad actual del suelo (mm) para la recomendación final.")
    args = parser.parse_args()

    t0 = time.perf_counter()

    # ------------------------------------------------------------------
    # ETAPA 0: Procesamiento de datos y física del suelo
    # ------------------------------------------------------------------
    print("[ETAPA 0] Procesando dataset de Estación Chumulco...")
    df = preparar_datos()
    df_train = df[df["split"] == "train"]
    df_test = df[df["split"] == "test"].copy()
    print(f"  Registros totales: {len(df)} h | train: {len(df_train)} h | test: {len(df_test)} h")

    # Estado inicial común al iniciar test (heredado del cierre de train)
    sim_train_nr = simular_balance_suelo(df_train, np.zeros(len(df_train)), s_inicial=160.0)
    s_inicial_test = float(sim_train_nr["suelo_mm"].iloc[-1])

    # ------------------------------------------------------------------
    # FASE 1: Modelo de Regresión Multi-Horizonte 24h (XGBoost)
    # ------------------------------------------------------------------
    print("\n[FASE 1] Entrenando modelos XGBoost (24h) en train y evaluando en test...")
    res_ml = entrenar_y_predecir(df)
    m = res_ml["metricas"]
    print(
        f"  ET0  (TEST) | XGBoost: MAE={m['et0_ml']['mae']:.4f}, RMSE={m['et0_ml']['rmse']:.4f}, R²={m['et0_ml']['r2']:.4f} "
        f"| Persistencia RMSE={m['et0_persistencia']['rmse']:.4f}"
    )
    print(
        f"  WDEL (TEST) | XGBoost: MAE={m['wdel_ml']['mae']:.2f}%, RMSE={m['wdel_ml']['rmse']:.2f}%, R²={m['wdel_ml']['r2']:.4f} "
        f"| Persistencia RMSE={m['wdel_persistencia']['rmse']:.2f}%"
    )

    # ------------------------------------------------------------------
    # FASE 2: Planificación Diaria Heurística en Lazo Cerrado (TEST)
    # ------------------------------------------------------------------
    print("\n[FASE 2] Simulando riego en lazo cerrado sobre clima real de test...")
    sim_nr = simular_balance_suelo(df_test, np.zeros(len(df_test)), s_inicial=s_inicial_test)
    es_trad = df_test.index.month.isin([10, 11, 12, 1, 2, 3]) & df_test.index.hour.isin([13, 18])
    sim_base = simular_balance_suelo(df_test, np.where(es_trad, 3.0, 0.0), s_inicial=s_inicial_test)
    sim_ia = simular_lazo_cerrado_test(df_test, res_ml["preds_test"], s_inicial=s_inicial_test)

    mask_temp = (df_test.index >= "2025-10-01") & (df_test.index <= "2026-03-31 23:00:00")
    mask_full = np.ones(len(df_test), dtype=bool)

    res_temp = {
        "Baseline_Tradicional": calcular_resumen(sim_base, sim_nr, sim_base, mask_temp),
        "Sistema_IA": calcular_resumen(sim_ia, sim_nr, sim_base, mask_temp),
    }
    res_full = {
        "Baseline_Tradicional": calcular_resumen(sim_base, sim_nr, sim_base, mask_full),
        "Sistema_IA": calcular_resumen(sim_ia, sim_nr, sim_base, mask_full),
    }

    # ------------------------------------------------------------------
    # RESULTADOS Y RECOMENDACIÓN FINAL
    # ------------------------------------------------------------------
    for titulo, bloque in [
        ("RESULTADOS — TEMPORADA DE RIEGO (OCT 2025 – MAR 2026)", res_temp),
        ("RESULTADOS — PERIODO COMPLETO DE TEST (OCT 2025 – NOV 2026)", res_full),
    ]:
        print(f"\n================ {titulo} ================")
        for nombre, r in bloque.items():
            print(
                f"  {nombre:22s} | Bombeo={r['agua_bombeada_mm']:6.1f} mm ({r['ahorro_pct']:+5.1f}%) "
                f"| WDEL={r['perdida_wdel_mm']:5.1f} mm ({r['perdida_wdel_pct']:4.1f}%) "
                f"| Perc.Extra={r['percolacion_extra_mm']:5.1f} mm | Estrés={r['horas_estres']:3d} h "
                f"| Micro={r['micro_riegos']}"
            )

    generar_graficos(df_test, m, sim_base, sim_ia, sim_nr, res_temp, res_full)

    # Recomendación operativa para las próximas 24h (usa último suelo real de la IA o --suelo)
    pm = res_ml["pronostico_manana"]
    suelo_consulta = args.suelo if args.suelo is not None else float(sim_ia["suelo_mm"].iloc[-1])
    rec = generar_recomendacion_riego(pm["fecha_base"], suelo_consulta, pm["et0_24h"], pm["wdel_24h"])
    imprimir_bloque_recomendacion(rec)

    resumen_json = {
        "tiempo_total_s": round(time.perf_counter() - t0, 1),
        "fase_1_ml": {k: v for k, v in m.items() if not k.endswith("_por_h")},
        "fase_2_temporada_oct2025_mar2026": res_temp,
        "fase_2_test_completo_oct2025_nov2026": res_full,
        "recomendacion_proximas_24h": rec,
    }
    (REPORTS_DIR / "resumen_resultados.json").write_text(
        json.dumps(resumen_json, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(f"\nGráficos y resumen guardados en: {REPORTS_DIR}")
    print(f"Flujo completo finalizado en {time.perf_counter() - t0:.1f} s.")


if __name__ == "__main__":
    main()
