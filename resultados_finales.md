# Resultados Finales y Viabilidad — Sistema de Riego Inteligente con IA

**Estación:** Chumulco, Mulchén (Región del Biobío, Chile — Red Agrometeorológica INIA)  
**Periodo:** `01-09-2024 00:00` a `30-11-2026 23:00` (`19.704` horas continuas, `UTC-4`)  
**Ejecución completa (un solo comando):** `python run_pipeline.py` (`~47 s` en CPU)

---

## 1. Arquitectura del Flujo Continuo
El proyecto se organiza en **4 módulos simples** ejecutados de corrido por `run_pipeline.py`:
1. **`datos.py` (Etapa 0):** Consolida los 7 CSV de Agromet, corrige fallos de sensores (huecos nocturnos de humedad relativa `<= 16h` y picos nocturnos de radiación con $R_a = 0$), calcula $ET_0$ (FAO-56) y $WDEL$ (Playán 2005), y separa `train` (`Sep 2024 – Sep 2025`) y `test` (`Oct 2025 – Nov 2026`) sin *data leakage*.
2. **`modelo_ml.py` (Fase 1 — Regresión 24h):** Construye `38` features causales claras y entrena `MultiOutputRegressor(XGBRegressor)` en `train` para predecir las próximas `24` horas de `et0_mm_h` y `wdel_pct`.
3. **`planificador.py` (Fase 2 — Planificación Heurística Diaria):** Regla diaria transparente en 4 pasos: proyecta el suelo sin riego, si se mantiene $\ge 139\text{ mm}$ no riega; si falta agua, asigna el volumen en las horas de menor $\widehat{WDEL}$ respetando $u_{\min} = 1.0\text{ mm}$, $u_{\max} = 5.0\text{ mm/h}$ y techo $165\text{ mm}$.
4. **`run_pipeline.py` (Resultados y Recomendación):** Ejecuta el flujo completo, genera las tablas/gráficos en `reports/` e imprime una **recomendación operativa de riego para las próximas 24 horas** (acepta `--suelo <mm>` para consultas personalizadas).

---

## 2. Resultados — Fase 1: Precisión Predictiva de XGBoost en `test` (`10.200` orígenes)

| Variable Objetivo | Modelo | MAE | RMSE | $R^2$ | Mejora RMSE vs. Persistencia 24h |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **`et0_mm_h`** | Persistencia 24h | `0.0402 mm/h` | `0.0799 mm/h` | `0.8030` | — |
| **`et0_mm_h`** | **XGBoost (24h)** | **`0.0338 mm/h`** | **`0.0614 mm/h`** | **`0.8836`** | **`+23.1%`** |
| **`wdel_pct`** | Persistencia 24h | `3.17%` | `4.70%` | `0.4715` | — |
| **`wdel_pct`** | **XGBoost (24h)** | **`2.57%`** | **`3.56%`** | **`0.6962`** | **`+24.2%`** |

![Predicción ML por horizonte en TEST](reports/1_prediccion_ml_test.png)

---

## 3. Resultados — Fase 2: Comparativa en Lazo Cerrado (`test`, $S_0 = 173.18\text{ mm}$)

### Ventana 1: Temporada de Riego (`Oct 2025 – Mar 2026`, `6` meses)
*(Comparación directa en los meses en que opera el agricultor tradicional).*

| Escenario | Agua bombeada | Ahorro | Pérdida $WDEL$ | Percolación extra | Estrés hídrico | Horas de bomba | $S_{\min}$ / $S_{\text{final}}$ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `Baseline_Tradicional` (`13h`/`18h`) | `1092.0 mm` (`10.920 m³/ha`) | `0.0%` | `175.8 mm (16.1%)` | `481.3 mm` | `0 h` | `364 h` | `163.0 / 179.9 mm` |
| **`Sistema_IA` (`XGBoost` + Heurística)** | **`488.9 mm`** (`4.889 m³/ha`) | **`+55.2%`** | **`33.6 mm (6.9%)`** | **`40.2 mm`** | **`0 h`** | **`150 h`** | `135.4 / 160.1 mm` |

### Ventana 2: Periodo Completo de `test` (`Oct 2025 – Nov 2026`, `14` meses)
*(Incluye operación bajo demanda en invierno `Abr–Sep 2026` y primavera `Oct–Nov 2026`).*

| Escenario | Agua bombeada | Ahorro | Pérdida $WDEL$ | Percolación extra | Estrés hídrico | Horas de bomba | $S_{\min}$ / $S_{\text{final}}$ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `Baseline_Tradicional` (`13h`/`18h`) | `1458.0 mm` (`14.580 m³/ha`) | `0.0%` | `223.2 mm (15.3%)` | `719.4 mm` | `270 h` | `486 h` | `132.5 / 179.3 mm` |
| **`Sistema_IA` (`XGBoost` + Heurística)** | **`569.7 mm`** (`5.697 m³/ha`) | **`+60.9%`** | **`37.0 mm (6.5%)`** | **`58.2 mm`** | **`0 h`** | **`190 h`** | `135.4 / 138.3 mm` |

* **Cero micro-riegos:** `0` eventos bajo `1.0 mm` en todo el periodo evaluado.
* **Reducción de pérdidas en `test` completo:** **`-83.4%`** en pérdida por evaporación/viento ($WDEL$), **`-91.9%`** en percolación extra por riego y **`-60.9%`** en horas activas de bombeo.

![Comparativa de riego y evolución del suelo](reports/2_comparativa_riego_test.png)
![Horarios de riego vs WDEL real](reports/3_horarios_riego_vs_wdel.png)

---

## 4. Ejemplo de Recomendación Operativa de Riego (Salida de `run_pipeline.py`)

Al cierre del dataset (`30-11-2026 23:00`, humedad del suelo `138.3 mm`, demanda proyectada 24h `4.76 mm`), el sistema proyecta caída a `133.5 mm` sin riego y emite automáticamente:
* **Acción recomendada:** **REGAR `6.08 mm` (`60.8 m³/ha`)**
  * `01-12-2026 00:00` → Aplicar `5.00 mm` (`50.0 m³/ha`) | $WDEL$ estimado: `10.2%`
  * `01-12-2026 05:00` → Aplicar `1.08 mm` (`10.8 m³/ha`) | $WDEL$ estimado: `6.9%`
* **Eficiencia estimada:** `9.6%` de pérdida media vs. `18.7%` si se regara a las `13:00` (**`9.1 pp` de ahorro directo**).

---

## 5. Conclusión: ¿Es Viable el Modelo?

> **Veredicto: SÍ — el sistema simplificado (`XGBoost` + Planificador Heurístico Diario) es plenamente viable.**

1. **Alto impacto con mínima complejidad:** Sin usar solvers complejos ni Deep Learning, logra **`+55.2%` de ahorro de agua** en temporada estival (`6.031 m³/ha`) y **`+60.9%`** en `14` meses (`8.883 m³/ha`), eliminando el **`100%` del estrés hídrico** (`0 h` vs. `270 h`).
2. **Rápido, ligero y entendible:** Todo el flujo —desde datos crudos hasta modelos entrenados, gráficos y recomendación operativa— corre en **`~47 segundos` en CPU** y queda contenido en 4 archivos claros y fáciles de mantener.
3. **Requisitos para despliegue en campo real:** Conectar sensores reales de humedad de suelo (en reemplazo del balance simulado), ajustar $K_c$ por etapa fenológica del cultivo, sumar pronóstico de precipitación (API meteorológica) y mantener activo el saneamiento automático de sensores de `datos.py`.
