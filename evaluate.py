import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import numpy as np
import pandas as pd

from main import ARCHIVO_SALIDA_FINAL, simular_balance_suelo
from optimizer import (
    ConfigOptimizador,
    construir_pronosticos_referencia,
    simular_lazo_cerrado,
)

BASE_DIR = Path(__file__).resolve().parent
DATASETS_DIR = BASE_DIR / "datasets"
REPORTS_DIR = BASE_DIR / "reports"

ARCHIVO_PREDS_ML = DATASETS_DIR / "predicciones_ml_test.csv"
ARCHIVO_SIM_IA_TEST = DATASETS_DIR / "simulacion_final_test_ia.csv"


# ==============================================================================
# 1. CÁLCULO DE MÉTRICAS POR VENTANA TEMPORAL
# ==============================================================================
def calcular_metricas_ventana(
    sim: pd.DataFrame,
    sim_sin_riego: pd.DataFrame,
    sim_baseline: pd.DataFrame,
    mask: np.ndarray,
    stats_solver: dict | None = None,
) -> dict:
    sub = sim.loc[mask]
    sub_nr = sim_sin_riego.loc[mask]
    sub_base = sim_baseline.loc[mask]

    bombeo = float(sub["riego_bruto_mm"].sum())
    bombeo_base = float(sub_base["riego_bruto_mm"].sum())
    ahorro_pct = ((bombeo_base - bombeo) / bombeo_base * 100.0) if bombeo_base > 0 else 0.0

    riego_ef = float(sub["riego_ef_mm"].sum())
    wdel_mm = float(sub["perdida_wdel_mm"].sum())
    wdel_pct = (wdel_mm / bombeo * 100.0) if bombeo > 0 else 0.0

    perc_total = float(sub["percolacion_mm"].sum())
    perc_natural = float(sub_nr["percolacion_mm"].sum())
    perc_extra = perc_total - perc_natural

    estres_h = int(sub["en_estres"].sum())
    s_min_obs = float(sub["suelo_mm"].min())
    s_final = float(sub["suelo_mm"].iloc[-1])

    eventos = sub["riego_bruto_mm"].values
    ev_pos = eventos[eventos > 0.0]

    res = {
        "horas_ventana": int(len(sub)),
        "agua_bombeada_mm": bombeo,
        "agua_bombeada_m3_ha": bombeo * 10.0,
        "ahorro_vs_baseline_pct": float(ahorro_pct),
        "riego_efectivo_mm": riego_ef,
        "perdida_wdel_mm": wdel_mm,
        "perdida_wdel_pct": float(wdel_pct),
        "percolacion_total_mm": perc_total,
        "percolacion_natural_mm": perc_natural,
        "percolacion_extra_riego_mm": float(perc_extra),
        "horas_estres": estres_h,
        "suelo_min_mm": s_min_obs,
        "suelo_final_mm": s_final,
        "horas_con_riego": int(len(ev_pos)),
        "dias_con_riego": int((sub["riego_bruto_mm"].resample("D").sum() > 0.0).sum()),
        "lamina_min_evento_mm": float(np.min(ev_pos)) if len(ev_pos) > 0 else 0.0,
        "lamina_max_evento_mm": float(np.max(ev_pos)) if len(ev_pos) > 0 else 0.0,
    }
    if stats_solver is not None:
        res["micro_riegos_bajo_umin"] = int(stats_solver["micro_riegos_bajo_umin"])
        res["tiempo_medio_solver_ms"] = float(stats_solver["tiempo_medio_solver_ms"])
    return res


def imprimir_tabla_ventana(titulo: str, metricas_por_escenario: dict) -> None:
    print(f"\n================ {titulo} ================")
    header = (
        f"{'Escenario':26s} | {'Bombeo (mm)':>11s} | {'Ahorro':>8s} | "
        f"{'WDEL (mm / %)':>17s} | {'Perc.Extra':>10s} | {'Estrés':>7s} | {'S_fin':>6s}"
    )
    print(header)
    print("-" * len(header))
    for nombre, m in metricas_por_escenario.items():
        wdel_str = f"{m['perdida_wdel_mm']:6.1f} ({m['perdida_wdel_pct']:4.1f}%)"
        print(
            f"{nombre:26s} | {m['agua_bombeada_mm']:11.1f} | {m['ahorro_vs_baseline_pct']:+7.1f}% | "
            f"{wdel_str:>17s} | {m['percolacion_extra_riego_mm']:8.1f}mm | {m['horas_estres']:5d} h | {m['suelo_final_mm']:6.1f}"
        )


# ==============================================================================
# 2. GENERACIÓN DE LOS 5 GRÁFICOS FINALES EN REPORTS/
# ==============================================================================
def generar_graficos_paso4(
    df_test: pd.DataFrame,
    sims: dict[str, pd.DataFrame],
    metricas_temp: dict,
    metricas_full: dict,
    config: ConfigOptimizador,
) -> None:
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------------
    # Gráfico 1: Barras comparativas (Temporada Oct25-Mar26 vs Test Completo)
    # ------------------------------------------------------------------
    escenarios_plot = [
        "Baseline_Tradicional",
        "Persistencia24h_MILP_24h",
        "IA_ML_MILP_24h",
        "IA_ML_MILP_6h",
        "Oraculo_MILP_24h",
    ]
    etiquetas_cortas = [
        "Baseline\nTradicional",
        "Persistencia\n+ MILP 24h",
        "IA ML\n+ MILP 24h",
        "IA ML\n+ MILP 6h",
        "Oráculo\n+ MILP 24h",
    ]

    fig, axes = plt.subplots(2, 2, figsize=(14, 9))
    x = np.arange(len(escenarios_plot))
    width = 0.36

    paneles = [
        ("agua_bombeada_mm", "Agua Total Bombeada (mm)", "mm", axes[0, 0]),
        ("perdida_wdel_mm", "Pérdida por Evaporación y Viento — WDEL (mm)", "mm", axes[0, 1]),
        ("percolacion_extra_riego_mm", "Percolación Extra Atribuible al Riego (mm)", "mm", axes[1, 0]),
        ("horas_estres", "Horas Totales de Estrés Hídrico (S < 135 mm)", "horas", axes[1, 1]),
    ]

    for clave, titulo, unidad, ax in paneles:
        v_temp = [metricas_temp[e][clave] for e in escenarios_plot]
        v_full = [metricas_full[e][clave] for e in escenarios_plot]

        b1 = ax.bar(x - width / 2, v_temp, width, label="Temp. Riego (Oct 25–Mar 26)", color="#2b8cbe", alpha=0.9)
        b2 = ax.bar(x + width / 2, v_full, width, label="Test Completo (Oct 25–Nov 26)", color="#1b9e77", alpha=0.9)

        ax.set_title(titulo, fontsize=10.5, fontweight="bold")
        ax.set_ylabel(unidad)
        ax.set_xticks(x)
        ax.set_xticklabels(etiquetas_cortas, fontsize=8.5)
        ax.grid(axis="y", linestyle="--", alpha=0.4)
        ax.legend(fontsize=8)

        max_v = max(max(v_temp), max(v_full), 1.0)
        ax.set_ylim(0, max_v * 1.18)
        for bars in (b1, b2):
            for bar in bars:
                val = bar.get_height()
                fmt = f"{val:.0f}" if clave == "horas_estres" else f"{val:.1f}"
                ax.text(
                    bar.get_x() + bar.get_width() / 2,
                    val + max_v * 0.02,
                    fmt,
                    ha="center",
                    va="bottom",
                    fontsize=7.5,
                )

    fig.suptitle("Comparativa de Escenarios en Lazo Cerrado — Estación Chumulco (TEST)", fontsize=13, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(REPORTS_DIR / "paso4_comparativa_barras_test.png", dpi=150)
    plt.close(fig)

    # ------------------------------------------------------------------
    # Gráfico 2: Evolución temporal de la humedad del suelo S(t) (14 meses)
    # ------------------------------------------------------------------
    fig, ax1 = plt.subplots(figsize=(14, 5.5))
    ax1.plot(df_test.index, sims["Sin_Riego"]["suelo_mm"], color="#999999", linestyle=":", linewidth=1.3, label="Sin Riego (contrafactual)")
    ax1.plot(df_test.index, sims["Baseline_Tradicional"]["suelo_mm"], color="#d62728", linewidth=1.4, alpha=0.85, label="Baseline Tradicional (13h/18h)")
    ax1.plot(df_test.index, sims["IA_ML_MILP_24h"]["suelo_mm"], color="#1b9e77", linewidth=1.8, label="IA ML + MILP 24h")
    ax1.plot(df_test.index, sims["Oraculo_MILP_24h"]["suelo_mm"], color="#2b5c8f", linestyle="--", linewidth=1.2, alpha=0.8, label="Oráculo + MILP 24h")

    ax1.axhline(config.s_max, color="#444444", linestyle="-.", linewidth=0.9, label=f"Capacidad de Campo ({config.s_max:.0f} mm)")
    ax1.axhline(config.s_techo_mm, color="#1f77b4", linestyle=":", linewidth=1.0, label=f"Techo operativo IA ({config.s_techo_mm:.0f} mm)")
    ax1.axhline(config.s_seguridad, color="#2ca02c", linestyle="--", linewidth=0.9, label=f"Margen seguridad IA ({config.s_seguridad:.0f} mm)")
    ax1.axhline(config.s_umbral, color="#e31a1c", linestyle="--", linewidth=1.2, label=f"Umbral de estrés ({config.s_umbral:.0f} mm)")
    ax1.axhspan(config.s_min, config.s_umbral, color="#ffcccc", alpha=0.25)

    ax1.set_ylabel("Agua en la zona radicular S(t) (mm)")
    ax1.set_ylim(88, 186)
    ax1.grid(True, linestyle="--", alpha=0.35)
    ax1.xaxis.set_major_locator(mdates.MonthLocator())
    ax1.xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))
    plt.setp(ax1.get_xticklabels(), rotation=35, ha="right")

    # Precipitación diaria en eje secundario
    ax2 = ax1.twinx()
    lluvia_d = df_test["precip_mm"].resample("D").sum()
    ax2.bar(lluvia_d.index, lluvia_d.values, width=1.0, color="#6baed6", alpha=0.35, label="Lluvia diaria (mm)")
    ax2.set_ylabel("Precipitación diaria (mm)", color="#3182bd")
    ax2.set_ylim(0, max(lluvia_d.max() * 2.5, 40.0))

    h1, l1 = ax1.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax1.legend(h1 + h2, l1 + l2, loc="lower left", ncol=3, fontsize=8, framealpha=0.9)
    ax1.set_title("Evolución de la Humedad del Suelo S(t) y Precipitación en TEST (Oct 2025 – Nov 2026)", fontweight="bold")
    fig.tight_layout()
    fig.savefig(REPORTS_DIR / "paso4_evolucion_suelo_test.png", dpi=150)
    plt.close(fig)

    # ------------------------------------------------------------------
    # Gráfico 3: Agua bombeada acumulada y pérdidas acumuladas
    # ------------------------------------------------------------------
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    estilos = {
        "Baseline_Tradicional": ("#d62728", "-", 2.0, "Baseline Tradicional"),
        "Persistencia24h_MILP_24h": ("#ff7f0e", "--", 1.5, "Persistencia 24h + MILP 24h"),
        "IA_ML_MILP_24h": ("#1b9e77", "-", 2.2, "IA ML + MILP 24h"),
        "IA_ML_MILP_6h": ("#7570b3", "-.", 1.5, "IA ML + MILP 6h (MPC)"),
        "Oraculo_MILP_24h": ("#2b5c8f", ":", 1.8, "Oráculo + MILP 24h"),
    }
    perc_nr_cum = sims["Sin_Riego"]["percolacion_mm"].cumsum()

    for esc, (col, ls, lw, lab) in estilos.items():
        s = sims[esc]
        axes[0].plot(df_test.index, s["riego_bruto_mm"].cumsum(), color=col, linestyle=ls, linewidth=lw, label=lab)
        perdida_total_cum = s["perdida_wdel_mm"].cumsum() + (s["percolacion_mm"].cumsum() - perc_nr_cum)
        axes[1].plot(df_test.index, perdida_total_cum, color=col, linestyle=ls, linewidth=lw, label=lab)

    axes[0].set_title("Agua Total Bombeada Acumulada (TEST)", fontweight="bold")
    axes[0].set_ylabel("Agua bombeada acumulada (mm)")
    axes[1].set_title("Pérdidas Acumuladas por Riego (WDEL + Percolación Extra)", fontweight="bold")
    axes[1].set_ylabel("Agua desperdiciada acumulada (mm)")

    for ax in axes:
        ax.grid(True, linestyle="--", alpha=0.4)
        ax.xaxis.set_major_locator(mdates.MonthLocator(interval=2))
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))
        plt.setp(ax.get_xticklabels(), rotation=30, ha="right")
        ax.legend(fontsize=8.5)

    fig.tight_layout()
    fig.savefig(REPORTS_DIR / "paso4_agua_acumulada_y_perdidas.png", dpi=150)
    plt.close(fig)

    # ------------------------------------------------------------------
    # Gráfico 4: Distribución horaria del riego (IA vs Tradicional) + WDEL real
    # ------------------------------------------------------------------
    fig, ax1 = plt.subplots(figsize=(12, 5))
    horas = np.arange(24)

    riego_ia_h = sims["IA_ML_MILP_24h"].groupby(df_test.index.hour)["riego_bruto_mm"].sum().reindex(horas, fill_value=0.0)
    riego_trad_h = sims["Baseline_Tradicional"].groupby(df_test.index.hour)["riego_bruto_mm"].sum().reindex(horas, fill_value=0.0)

    mask_oct_mar = df_test.index.month.isin([10, 11, 12, 1, 2, 3])
    wdel_horario_real = df_test.loc[mask_oct_mar].groupby(df_test.loc[mask_oct_mar].index.hour)["wdel_pct"].mean().reindex(horas)

    ax1.bar(horas - 0.18, riego_trad_h.values, width=0.36, color="#d62728", alpha=0.75, label="Baseline Tradicional (mm acum.)")
    ax1.bar(horas + 0.18, riego_ia_h.values, width=0.36, color="#1b9e77", alpha=0.9, label="IA ML + MILP 24h (mm acum.)")
    ax1.set_xlabel("Hora del día (UTC-4)")
    ax1.set_ylabel("Agua total bombeada acumulada por hora (mm)")
    ax1.set_xticks(horas)
    ax1.grid(axis="y", linestyle="--", alpha=0.35)

    ax2 = ax1.twinx()
    ax2.plot(horas, wdel_horario_real.values, "-o", color="#2b5c8f", linewidth=2.0, markersize=4.5, label="WDEL real medio Oct–Mar (%)")
    ax2.set_ylabel("WDEL promedio real (%)", color="#2b5c8f")
    ax2.set_ylim(0, max(wdel_horario_real.max() * 1.25, 20.0))

    h1, l1 = ax1.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax1.legend(h1 + h2, l1 + l2, loc="upper left", fontsize=8.5)
    ax1.set_title("Distribución Horaria del Riego (IA vs. Tradicional) y Perfil Real de Pérdida WDEL", fontweight="bold")
    fig.tight_layout()
    fig.savefig(REPORTS_DIR / "paso4_distribucion_horaria_riego.png", dpi=150)
    plt.close(fig)

    # ------------------------------------------------------------------
    # Gráfico 5: Zoom 14 días en pico de verano (10–24 de enero 2026)
    # ------------------------------------------------------------------
    z_ini, z_fin = "2026-01-10 00:00:00", "2026-01-24 23:00:00"
    z_df = df_test.loc[z_ini:z_fin]
    z_trad = sims["Baseline_Tradicional"].loc[z_ini:z_fin]
    z_ia = sims["IA_ML_MILP_24h"].loc[z_ini:z_fin]

    fig, (ax_top, ax_bot) = plt.subplots(2, 1, figsize=(14, 7), sharex=True)

    ax_top.plot(z_df.index, z_trad["suelo_mm"], color="#d62728", linewidth=1.6, label="Baseline Tradicional")
    ax_top.plot(z_df.index, z_ia["suelo_mm"], color="#1b9e77", linewidth=2.0, label="IA ML + MILP 24h")
    ax_top.axhline(config.s_seguridad, color="#2ca02c", linestyle="--", linewidth=1.0, label=f"Seguridad IA ({config.s_seguridad:.0f} mm)")
    ax_top.axhline(config.s_umbral, color="#e31a1c", linestyle="--", linewidth=1.2, label=f"Umbral estrés ({config.s_umbral:.0f} mm)")
    ax_top.set_ylabel("Humedad del suelo S(t) (mm)")
    ax_top.set_title("Zoom en Pico de Verano (10–24 Ene 2026): Control de Humedad y Horarios de Riego", fontweight="bold")
    ax_top.grid(True, linestyle="--", alpha=0.35)
    ax_top.legend(loc="upper right", fontsize=8.5)

    ax_bot.bar(z_df.index, z_trad["riego_bruto_mm"], width=0.04, color="#d62728", alpha=0.75, label="Riego Tradicional (mm/h)")
    ax_bot.bar(z_df.index, z_ia["riego_bruto_mm"], width=0.04, color="#1b9e77", alpha=0.95, label="Riego IA ML + MILP 24h (mm/h)")
    ax_bot.set_ylabel("Riego bruto aplicado (mm/h)")
    ax_bot.grid(True, linestyle="--", alpha=0.35)

    ax_wdel = ax_bot.twinx()
    ax_wdel.plot(z_df.index, z_df["wdel_pct"], color="#2b5c8f", alpha=0.55, linewidth=1.1, label="WDEL real (%)")
    ax_wdel.set_ylabel("WDEL real (%)", color="#2b5c8f")

    ax_bot.xaxis.set_major_locator(mdates.DayLocator(interval=2))
    ax_bot.xaxis.set_major_formatter(mdates.DateFormatter("%d %b"))
    h1, l1 = ax_bot.get_legend_handles_labels()
    h2, l2 = ax_wdel.get_legend_handles_labels()
    ax_bot.legend(h1 + h2, l1 + l2, loc="upper right", fontsize=8.5)

    fig.tight_layout()
    fig.savefig(REPORTS_DIR / "paso4_zoom_verano_pico.png", dpi=150)
    plt.close(fig)


# ==============================================================================
# 3. PIPELINE PRINCIPAL DEL PASO 4
# ==============================================================================
def main() -> None:
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    DATASETS_DIR.mkdir(parents=True, exist_ok=True)

    df_completo = pd.read_csv(ARCHIVO_SALIDA_FINAL, index_col="fecha", parse_dates=True, encoding="utf-8").sort_index()
    pron_ml = pd.read_csv(ARCHIVO_PREDS_ML, index_col="fecha_origen", parse_dates=True, encoding="utf-8").sort_index()

    df_train = df_completo[df_completo["split"] == "train"]
    df_test = df_completo[df_completo["split"] == "test"].copy()

    # Estado inicial común exacto heredado del cierre de train (2025-09-30 23:00)
    s_inicial_test = float(df_train["suelo_mm"].iloc[-1])
    print("--- CONFIGURACIÓN EVALUACIÓN FINAL EN LAZO CERRADO (PASO 4) ---")
    print(f"Periodo TEST completo:        {df_test.index.min()} -> {df_test.index.max()} ({len(df_test)} h)")
    print(f"Humedad inicial común (S_0):  {s_inicial_test:.4f} mm (cierre de train)")

    # Pronósticos de referencia construidos sobre df_completo para preservar lags en 2025-10-01
    pron_pers = construir_pronosticos_referencia(df_completo, "persistencia_24h")
    pron_orac = construir_pronosticos_referencia(df_completo, "oraculo")

    cfg_24 = ConfigOptimizador(paso_replanificacion_h=24)
    cfg_6 = ConfigOptimizador(paso_replanificacion_h=6)

    # 1. Contrafactual Sin Riego
    sim_sin_riego = simular_balance_suelo(
        df_test,
        riego_bruto_mm=np.zeros(len(df_test), dtype=float),
        kc_cultivo=cfg_24.kc_cultivo,
        s_max=cfg_24.s_max,
        s_min=cfg_24.s_min,
        fraccion_agotamiento=cfg_24.fraccion_agotamiento,
        s_inicial=s_inicial_test,
    )

    # 2. Baseline Tradicional (3 mm a las 13:00 y 18:00 en Oct-Mar)
    es_temp = df_test.index.month.isin([10, 11, 12, 1, 2, 3])
    es_hora = df_test.index.hour.isin([13, 18])
    riego_trad = np.where(es_temp & es_hora, 3.0, 0.0)
    sim_baseline = simular_balance_suelo(
        df_test,
        riego_bruto_mm=riego_trad,
        kc_cultivo=cfg_24.kc_cultivo,
        s_max=cfg_24.s_max,
        s_min=cfg_24.s_min,
        fraccion_agotamiento=cfg_24.fraccion_agotamiento,
        s_inicial=s_inicial_test,
    )
    # Comprobar paridad exacta con el split 'test' guardado por main.py
    assert np.allclose(sim_baseline["suelo_mm"].values, df_test["suelo_mm"].values, atol=1e-9), (
        "Discrepancia entre Baseline Tradicional recalculado y dataset_simulado_chumulco_final.csv"
    )
    print("Verificación paridad Baseline Tradicional vs main.py: OK")

    # 3-6. Estrategias basadas en Optimizador MILP
    print("Ejecutando simulaciones en lazo cerrado (MILP)...")
    sim_ia_24, stats_ia_24 = simular_lazo_cerrado(df_test, pron_ml, config=cfg_24, s_inicial=s_inicial_test)
    sim_ia_6, stats_ia_6 = simular_lazo_cerrado(df_test, pron_ml, config=cfg_6, s_inicial=s_inicial_test)
    sim_pers_24, stats_pers_24 = simular_lazo_cerrado(df_test, pron_pers, config=cfg_24, s_inicial=s_inicial_test)
    sim_orac_24, stats_orac_24 = simular_lazo_cerrado(df_test, pron_orac, config=cfg_24, s_inicial=s_inicial_test)

    sims = {
        "Sin_Riego": sim_sin_riego,
        "Baseline_Tradicional": sim_baseline,
        "IA_ML_MILP_24h": sim_ia_24,
        "IA_ML_MILP_6h": sim_ia_6,
        "Persistencia24h_MILP_24h": sim_pers_24,
        "Oraculo_MILP_24h": sim_orac_24,
    }
    stats_map = {
        "Sin_Riego": None,
        "Baseline_Tradicional": None,
        "IA_ML_MILP_24h": stats_ia_24,
        "IA_ML_MILP_6h": stats_ia_6,
        "Persistencia24h_MILP_24h": stats_pers_24,
        "Oraculo_MILP_24h": stats_orac_24,
    }

    # Verificación estricta de cero micro-riegos en todas las estrategias MILP
    for nombre, st in stats_map.items():
        if st is not None:
            assert st["micro_riegos_bajo_umin"] == 0, f"Micro-riegos detectados en {nombre}"
    print("Verificación cero micro-riegos (<1.0 mm) en todos los escenarios MILP: OK")

    # Máscaras de las dos ventanas principales + sub-periodos
    mask_temp_oct25_mar26 = (df_test.index >= "2025-10-01 00:00:00") & (df_test.index <= "2026-03-31 23:00:00")
    mask_full = np.ones(len(df_test), dtype=bool)
    mask_invierno = (df_test.index >= "2026-04-01 00:00:00") & (df_test.index <= "2026-09-30 23:00:00")
    mask_primavera = (df_test.index >= "2026-10-01 00:00:00") & (df_test.index <= "2026-11-30 23:00:00")

    metricas_temp = {}
    metricas_full = {}
    metricas_inv = {}
    metricas_prim = {}

    for nombre, sim in sims.items():
        st = stats_map[nombre]
        metricas_temp[nombre] = calcular_metricas_ventana(sim, sim_sin_riego, sim_baseline, mask_temp_oct25_mar26, st)
        metricas_full[nombre] = calcular_metricas_ventana(sim, sim_sin_riego, sim_baseline, mask_full, st)
        metricas_inv[nombre] = calcular_metricas_ventana(sim, sim_sin_riego, sim_baseline, mask_invierno, st)
        metricas_prim[nombre] = calcular_metricas_ventana(sim, sim_sin_riego, sim_baseline, mask_primavera, st)

    imprimir_tabla_ventana("VENTANA 1: TEMPORADA DE RIEGO (OCT 2025 – MAR 2026)", metricas_temp)
    imprimir_tabla_ventana("VENTANA 2: PERIODO COMPLETO DE TEST (OCT 2025 – NOV 2026)", metricas_full)
    imprimir_tabla_ventana("DESGLOSE INVIERNO (ABR 2026 – SEP 2026)", metricas_inv)
    imprimir_tabla_ventana("DESGLOSE PRIMAVERA (OCT 2026 – NOV 2026)", metricas_prim)

    # Exportar tabla comparativa consolidada en CSV
    filas_csv = []
    for etiqueta_ventana, d_met in [
        ("Temporada_Riego_Oct2025_Mar2026", metricas_temp),
        ("Test_Completo_Oct2025_Nov2026", metricas_full),
        ("Invierno_Abr2026_Sep2026", metricas_inv),
        ("Primavera_Oct2026_Nov2026", metricas_prim),
    ]:
        for esc, m in d_met.items():
            fila = {"ventana": etiqueta_ventana, "escenario": esc}
            fila.update(m)
            filas_csv.append(fila)
    df_tabla = pd.DataFrame(filas_csv)
    ruta_tabla = REPORTS_DIR / "tabla_comparativa_paso4.csv"
    df_tabla.to_csv(ruta_tabla, index=False, encoding="utf-8")

    # Exportar serie horaria final del sistema principal (IA_ML_MILP_24h)
    sim_ia_export = sim_ia_24.copy()
    sim_ia_export["percolacion_sin_riego_mm"] = sim_sin_riego["percolacion_mm"]
    sim_ia_export["percolacion_extra_riego_mm"] = sim_ia_24["percolacion_mm"] - sim_sin_riego["percolacion_mm"]
    sim_ia_export.to_csv(ARCHIVO_SIM_IA_TEST, encoding="utf-8")

    # Exportar reporte JSON completo
    riego_horario_ia = (
        sim_ia_24.groupby(df_test.index.hour)["riego_bruto_mm"].sum().reindex(range(24), fill_value=0.0)
    )
    reporte_json = {
        "configuracion": {
            "s_inicial_test_mm": s_inicial_test,
            "kc_cultivo": cfg_24.kc_cultivo,
            "s_max_mm": cfg_24.s_max,
            "s_min_mm": cfg_24.s_min,
            "s_umbral_mm": cfg_24.s_umbral,
            "s_seguridad_mm": cfg_24.s_seguridad,
            "s_techo_mm": cfg_24.s_techo_mm,
            "u_min_mm": cfg_24.u_min_mm,
            "u_max_mm": cfg_24.u_max_mm,
            "max_horas_riego_dia": cfg_24.max_horas_riego_dia,
        },
        "temporada_riego_oct2025_mar2026": metricas_temp,
        "test_completo_oct2025_nov2026": metricas_full,
        "desglose_invierno_abr2026_sep2026": metricas_inv,
        "desglose_primavera_oct2026_nov2026": metricas_prim,
        "estadisticas_solver": {k: v for k, v in stats_map.items() if v is not None},
        "distribucion_horaria_riego_ia_24h_mm": {str(h): float(v) for h, v in riego_horario_ia.items()},
    }
    ruta_json = REPORTS_DIR / "metricas_paso4_evaluacion.json"
    ruta_json.write_text(json.dumps(reporte_json, indent=2, ensure_ascii=False), encoding="utf-8")

    # Generar los 5 gráficos finales
    generar_graficos_paso4(df_test, sims, metricas_temp, metricas_full, cfg_24)

    print(f"\nTabla comparativa guardada en:  {ruta_tabla}")
    print(f"Reporte JSON guardado en:       {ruta_json}")
    print(f"Serie horaria IA guardada en:   {ARCHIVO_SIM_IA_TEST}")
    print(f"5 gráficos finales guardados en: {REPORTS_DIR}")


if __name__ == "__main__":
    main()
