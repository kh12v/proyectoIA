# Contexto del Proyecto: Optimización de Riego Agrícola mediante Machine Learning

Este documento resume la arquitectura actual, los datos y el flujo continuo del proyecto de planificación horaria de riego agrícola para la **Estación Chumulco** (Mulchén, Región del Biobío, Chile).

---

## 1. Objetivo y Flujo Continuo (`python run_pipeline.py`)
Maximizar la eficiencia hídrica agrícola a **resolución horaria** mediante un pipeline sencillo, rápido (`~47 s` en CPU) y modular en **4 archivos**:

1. **`datos.py` (Etapa 0 — Procesamiento y Física):**
   * Consolida los 7 CSV de INIA Agromet en `datasets/datos_consolidados_chumulco_sep2024_nov2026.csv` (`19.704` horas, `01-09-2024 00:00` a `30-11-2026 23:00`, `UTC-4`).
   * Sanea fallos de sensores: invalida horas con `*_pct_datos < 50%`, interpola huecos (`limit=6h` general; `limit=16h` en `hr_pct` por fallos nocturnos de oct–nov 2026) y corrige a `0 W/m²` las lecturas nocturnas anómalas de radiación cuando $R_a = 0$.
   * Calcula $ET_0$ horaria (**FAO-56 Penman-Monteith**, Chumulco: `lat=-37.78923`, `lon=-72.27794`, `alt=131.5 m`, `lz=60.0`), pérdida por aire/viento $WDEL$ (**Playán et al., 2005**) y balance hídrico del suelo ($K_c=0.85$, $S_{\max}=180\text{ mm}$, $S_{\min}=90\text{ mm}$, $S_{\text{umbral}}=135\text{ mm}$).
   * Etiqueta `split`: **`train`** (`2024-09-01` a `2025-09-30`) y **`test`** (`2025-10-01` a `2026-11-30`).
2. **`modelo_ml.py` (Fase 1 — Regresión Multi-Horizonte 24h con XGBoost):**
   * Construye `38` features estrictamente causales ($\le t$) y entrena `MultiOutputRegressor(XGBRegressor)` únicamente en `train` (descartando las últimas 24h de `train` como orígenes para garantizar cero *data leakage*).
   * Predice las próximas 24 horas de `et0_mm_h` (`R² = 0.8836`) y `wdel_pct` (`R² = 0.6962`) en `test` y genera el pronóstico de las próximas 24 horas desde el último registro.
3. **`planificador.py` (Fase 2 — Planificación Heurística Diaria y Recomendación):**
   * Regla diaria en 4 pasos: proyecta el suelo sin riego; si se mantiene $\ge 139\text{ mm}$ no riega; si hay déficit, asigna agua en las horas de menor $\widehat{WDEL}$ respetando $u_{\min}=1.0\text{ mm}$, $u_{\max}=5.0\text{ mm/h}$ y techo $165\text{ mm}$.
   * Emite una recomendación práctica de riego (horas exactas, lámina en `mm` y $\text{m}^3/\text{ha}$, y $WDEL$ estimado).
4. **`run_pipeline.py` (Orquestador Principal):**
   * Ejecuta todo el flujo de corrido (`python run_pipeline.py` o `python run_pipeline.py --suelo 141.0`), guarda los 3 gráficos y el resumen JSON en `reports/` e imprime resultados y recomendación final.

---

## 2. Resultados Verificados y Reporte Completo
Ver detalle completo de métricas, gráficos y análisis de viabilidad en `resultados_finales.md`:
* **Temporada de riego (`Oct 2025 – Mar 2026`):** `488.9 mm` vs. `1092.0 mm` tradicional (**`+55.2%` ahorro**), $WDEL$ `6.9%` vs. `16.1%`, percolación extra `40.2` vs. `481.3 mm`, **`0 h` estrés**.
* **Periodo completo de `test` (`Oct 2025 – Nov 2026`):** `569.7 mm` vs. `1458.0 mm` tradicional (**`+60.9%` ahorro**), $WDEL$ `6.5%` vs. `15.3%`, percolación extra `58.2` vs. `719.4 mm`, **`0 h` estrés** vs. `270 h`.

---

## 3. Estructura del Repositorio (Listo para GitHub)
* Código: `datos.py`, `modelo_ml.py`, `planificador.py`, `run_pipeline.py`.
* Documentación: `contexto_del_proyecto_de_riego_con_ia.md`, `resultados_finales.md`.
* Reportes: `reports/resumen_resultados.json` y 3 gráficos `reports/1_*.png`, `2_*.png`, `3_*.png`.
* Excluidos en `.gitignore`: `datasets/`, `oldDatasets/`, `models/*.joblib` y cachés de Python.
