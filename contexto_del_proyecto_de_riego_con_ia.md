# Contexto del Proyecto: Optimización de Riego Agrícola mediante Machine Learning

Este documento resume el estado actual, los datos, la arquitectura física y los objetivos pendientes del proyecto para que el agente de IA (Gemini en Antigravity) pueda continuar el desarrollo de forma autónoma y consistente.

---

## 1. Objetivo del Proyecto
Desarrollar un sistema de Inteligencia Artificial capaz de planificar el riego agrícola a **resolución horaria** para maximizar la eficiencia hídrica.

* **Problema base:** Un agricultor tradicional riega a horarios fijos (ej. 13:00 y 18:00 hrs en temporada seca), desperdiciando agua por evaporación, arrastre de viento y exceso de percolación (regar con suelo húmedo o antes de lluvias).
* **Solución propuesta (Arquitectura en 2 fases):**
  1. **Módulo Predictivo (Regresión ML):** Predecir para las próximas 24 horas la evapotranspiración de referencia ($ET_0$) y el porcentaje de pérdida por evaporación y arrastre de viento ($WDEL$) usando historial climático horario.
  2. **Módulo Optimizador:** Tomar las predicciones de las próximas 24 horas y el estado actual de humedad del suelo para decidir **a qué hora exacta y cuánta agua regar**, minimizando el agua bombeada y evitando el estrés hídrico del cultivo.

---

## 2. Datos Disponibles y Ubicación
Los datos provienen de la **Red Agrometeorológica de INIA (Agromet Chile)**, específicamente de la **Estación Chumulco** (Región del Biobío, Chile).

### Parámetros Físicos de la Estación
* **Latitud:** `-37.78923` ($37^\circ 47' 21''$ Sur)
* **Longitud:** `-72.27794` ($72^\circ 16' 41''$ Oeste)
* **Altitud:** `131.5 m` s.n.m. (punto medio del rango real 116–147 m)
* **Huso horario:** `UTC-4` fijo todo el año (`lz_deg = 60.0`)
* **Altura del anemómetro:** `2 m` (estándar OMM; equivale directamente a $u_2$ en FAO-56, sin factor de corrección)

### Dataset Consolidado
* **Directorio de datos:** `datasets/` (excluido de Git junto con `oldDatasets/` en `.gitignore`).
* **Archivo:** `datasets/datos_consolidados_chumulco_sep2024_nov2026.csv` (codificación `UTF-8`, separador `,`, decimal `.`)
* **Rango temporal:** `01-09-2024 00:00` hasta `30-11-2026 23:00` (27 meses continuos a resolución horaria, ~19.704 filas). *Nota: Se descartó enero–agosto de 2024 porque la estación estuvo desconectada en ese periodo.*
* **Formato de fecha:** `DD-MM-YYYY HH:MM` en la columna `tiempo_utc_4`.
* **Columnas principales:**
  * `temperatura_aire_c` ($^\circ\text{C}$)
  * `humedad_relativa_pct` ($\%$)
  * `precipitacion_acumulada_mm` ($\text{mm/h}$ — **IMPORTANTE:** ya corresponde al acumulado *dentro de cada hora*, NO es un acumulado diario; **no** se debe aplicar `.diff()`).
  * `radiacion_solar_wm2` ($\text{W/m}^2$)
  * `velocidad_viento_kmh` ($\text{km/h}$)
  * `rafaga_viento_kmh` ($\text{km/h}$) y `direccion_viento_grados` ($^\circ$) *(opcionales)*
  * Columnas de calidad asociadas: `*_pct_datos` (porcentaje de datos válidos en cada hora).

---

## 3. Qué se Tiene Implementado (Estado Actual)

### A. Script Consolidador (`process_csvs`)
Une los 7 archivos CSV individuales exportados desde Agromet (ubicados en `datasets/`, saltando las 5 filas de metadatos y validando los timestamps con regex `^\d{2}-\d{2}-\d{4}\s+\d{2}:\d{2}$`) en `datasets/datos_consolidados_chumulco_sep2024_nov2026.csv`.

### B. Simulador Físico Horario y Generación de Baseline
Se optó por **no usar AquaCrop** (porque opera a escala diaria) e implementar un balance hídrico horario propio en Python (`Pandas` + `NumPy`) basado en **FAO-56**:

1. **`cargar_agromet()`:** Carga el CSV consolidado (`datasets/datos_consolidados_chumulco_sep2024_nov2026.csv`), invalida lecturas con `*_pct_datos < 50%`, interpola huecos de sensor y convierte unidades (`viento_ms` en $\text{m/s}$, `rad_mj` en $\text{MJ/(m}^2\cdot\text{h)}$).
   * **Decisión de imputación en Humedad Relativa (Opción A — registro de cambio):** En el dataset `sep2024–nov2026`, la variable `humedad_relativa_pct` presenta `245` horas inválidas (`NaN` o `pct_datos < 50%`), principalmente en horario nocturno/madrugada entre octubre y noviembre de 2026, incluyendo `16` rachas consecutivas de entre `7` y `14` horas (mientras el resto de las variables solo presenta un único hueco de `6` horas el `11-01-2025`). Con el límite anterior de `6` horas, `dropna()` eliminaba filas dentro del periodo `test` y rompía la continuidad horaria estricta (`0` saltos mayores a 1 hora). Para preservar las `19.704` horas continuas sin eliminar registros, se mantuvo `limit=6` para temperatura, radiación, velocidad de viento, ráfaga y dirección de viento (con interpolación circular `sin/cos` para dirección), y se amplió específicamente a `limit=16` (`max_gap_hr=16`, recortado a `[0, 100]%`) para `hr_pct`, añadiendo la columna booleana `hr_imputada` para mantener trazabilidad de las horas reconstruidas.
2. **`calcular_ra_horario()` y `filtrar_radiacion_nocturna()`:** Calcula la radiación extraterrestre horaria ($R_a$) según FAO-56 (Ecs. 28–33) acotando el intervalo horario al ángulo de puesta del sol $[-\omega_s, \omega_s]$, y aplica un filtro físico que corrige a `0.0 W/m²` (`0.0 MJ/(m²·h)`) las lecturas positivas durante la noche astronómica ($R_a = 0$), registrando la columna booleana `rad_corregida`.
   * **Justificación (registro de cambio):** Durante la validación de calidad se detectaron fallos eléctricos del piranómetro en agosto y octubre de 2026 (coincidentes con el periodo de fallos del sensor de humedad), con picos nocturnos anómalos de hasta `597.6 W/m²` entre las `23:00` y `04:00` que generaban $ET_0$ artificiales ($\approx 0.31\text{ mm/h}$) en plena noche. El filtro corrigió `602` horas con $R_a = 0$ (`80` con radiación $> 5\text{ W/m}^2$, y el resto ruido residual mínimo de crepúsculo), logrando que las 5 pruebas de calidad pasen sin anomalías y evitando estrés hídrico ficticio en el periodo `test`.
3. **`calcular_et0_horario()`:** Calcula el Déficit de Presión de Vapor ($VPD$ en $\text{kPa}$) y la Evapotranspiración de Referencia Horaria ($ET_0$ en $\text{mm/h}$) mediante la ecuación horaria de **FAO-56 Penman-Monteith**, reutilizando `calcular_ra_horario()`.
4. **`calcular_wdel()`:** Calcula el porcentaje de agua perdida por evaporación y arrastre de viento al regar por aspersión mediante la ecuación de **Playán et al. (2005)**:
   $$WDEL(\%) = \text{clip}\left(20.3 + 0.214 \cdot U^2 - 0.00229 \cdot HR^2, \; 1.0, \; 60.0\right)$$
   Y define la eficiencia de riego horaria: $\text{eficiencia\_riego} = 1 - \frac{WDEL(\%)}{100}$.
5. **`simular_balance_suelo()`:** Actualiza hora a hora el agua en la zona radicular ($S(t)$ en $\text{mm}$):
   $$S(t) = S(t-1) + P(t) + I_{\text{ef}}(t) - ET_a(t) - DP(t)$$
   * **Parámetros agronómicos actuales:**
     * $K_c = 0.85$ (valor medio estacional de referencia según FAO-56, Tabla 12, representativo de cultivos regados del Biobío).
     * Capacidad de Campo: $S_{\max} = 180.0\text{ mm}$ (suelo franco, 60 cm de raíz).
     * Punto de Marchitez Permanente: $S_{\min} = 90.0\text{ mm}$.
     * Fracción de agotamiento antes de estrés: $p = 0.5$ ($S_{\text{umbral}} = 135.0\text{ mm}$).
   * Calcula: evapotranspiración real ($ET_a$), agua efectiva ($I_{\text{ef}}$), pérdida por aire/viento ($WDEL$), percolación profunda ($DP$) y horas en estrés hídrico ($S(t) < S_{\text{umbral}}$).
6. **`ejecutar_pruebas_calidad()`:** Batería de 5 validaciones (continuidad horaria, radiación nocturna, $ET_0$ diaria enero vs. julio, perfil horario de $WDEL$ y comparativa verano Train vs. Test). **Estado: 5/5 pruebas `OK`.**
7. **Dataset de salida:** `datasets/dataset_simulado_chumulco_final.csv`, que incluye la columna `split`, las banderas de preprocesamiento (`hr_imputada`, `rad_corregida`) y las columnas de percolación desglosada (`percolacion_sin_riego_mm`, `percolacion_extra_riego_mm`):
   * **`train`:** `2024-09-01` al `2025-09-30` (9.480 horas; 1 año completo + 1er verano).
   * **`test`:** `2025-10-01` al `2026-11-30` (10.224 horas; 2do verano completo para evaluación).
8. **Baseline oficial a vencer (periodo `test`):** Agricultor tradicional regando `3.0 mm` a las `13:00` y `3.0 mm` a las `18:00` durante temporada de riego (octubre–marzo), aislando la percolación causada por riego de la percolación natural por lluvia invernal:
   * Agua total bombeada: `1458.0 mm`
   * Pérdida por aire/viento ($WDEL$): `223.2 mm` (`15.3%`)
   * Percolación total: `1160.1 mm` (`440.7 mm` natural por lluvia + **`719.4 mm` extra por riego**)
   * Horas de estrés hídrico: `270 hrs` (vs. `5164 hrs` sin riego)

---

## 4. Qué se Debe Conseguir (Hoja de Ruta para Antigravity)

### Paso 1: Validación del Dataset Final
* Ejecutar el simulador sobre `datos_consolidados_chumulco_sep2024_nov2026.csv` y verificar que las 5 pruebas de sanidad pasen sin anomalías (0 saltos mayores a 1 hora; si existieran huecos pequeños en 2026, imputarlos sin romper la continuidad temporal).

### Paso 2: Ingeniería de Características y Modelo de Regresión Multi-Horizonte (24h)
* **Diseño técnico detallado:** Documentado en `plan_paso2_ml.md` (evaluación comparativa sin *data leakage* en validación temporal interna `TimeSeriesSplit(n_splits=5, gap=48)` dentro de `train` de **Persistencia 24h**, **XGBoost** y **HistGradientBoosting** bajo dos estrategias multi-horizonte —*Directo 24 modelos* vs. *Unificado 1 modelo*—, sin LSTM, con selección automática previa a tocar `test`).
* **Objetivo:** En el instante $t$, predecir la curva horaria de las próximas 24 horas ($t+1, \dots, t+24$) para:
  * `et0_mm_h` (demanda atmosférica)
  * `wdel_pct` (pérdida esperada al regar en cada hora)
* **Features sugeridas:**
  * Rezagos (*lags*) de las últimas 24–48 horas de temperatura, humedad relativa, radiación, viento, $ET_0$ y $WDEL$.
  * Estadísticos móviles (promedios/máximos de 6h, 12h, 24h).
  * Variables temporales cíclicas: $\sin/\cos$ de la hora del día y del día del año.
* **Modelos a probar:** `XGBoost` o `LightGBM` (con `MultiOutputRegressor` o modelos directos por horizonte) y comparar opcionalmente contra una red `LSTM` o un baseline de persistencia.
* **Regla estricta:** Entrenar **únicamente** en `split == 'train'` y evaluar métricas de regresión ($MAE$, $RMSE$, $R^2$) en `split == 'test'`. Cero *data leakage*.

### Paso 3: Motor de Optimización de Horarios de Riego
* **Diseño técnico detallado:** Documentado en `plan_paso3_optimizador.md` (formulación **MILP** con `scipy.optimize.milp` / HiGHS en `optimizer.py`, $u_{\min} = 1.0\text{ mm}$, $u_{\max} = 5.0\text{ mm/h}$, $S_{\text{seg}} = 139.0\text{ mm}$ calibrado exclusivamente en `train`, $S_{\text{techo}} = 165.0\text{ mm}$, operación bajo demanda todo el año y `paso_replanificacion_h` configurable en `24h` por defecto o `6h` MPC).
* Diseñar un algoritmo de planificación (ej. programación lineal, búsqueda heurística o regla de optimización diaria con horizonte móvil de 24h) que, al inicio de cada día (o cada bloque horario) en temporada de riego:
  1. Consulte la humedad actual del suelo $S(t)$ y las predicciones de las próximas 24 horas ($\widehat{ET}_0$ y $\widehat{WDEL}$).
  2. Determine si el cultivo requiere riego para no caer por debajo de $S_{\text{umbral}} = 135\text{ mm}$ y sin superar $S_{\max} = 180\text{ mm}$.
  3. Seleccione las horas de las próximas 24h con **menor pérdida predicha ($\widehat{WDEL}$)** para aplicar la lámina óptima de agua.

### Paso 4: Simulación en Lazo Cerrado y Comparativa Final (Periodo `test`) — **COMPLETADO**
* **Diseño y resultados verificados:** Documentados en `plan_paso4_evaluacion.md` y ejecutados en `evaluate.py` sobre los 6 escenarios (`Sin_Riego`, `Baseline_Tradicional`, `IA_ML_MILP_24h`, `IA_ML_MILP_6h`, `Persistencia24h_MILP_24h`, `Oraculo_MILP_24h`) desde $S_0 = 173.18\text{ mm}$:
  * **Temporada de riego (`Oct 2025 – Mar 2026`):** `IA_ML_MILP_24h` bombea `483.0 mm` vs. `1092.0 mm` del Baseline (**`+55.8%` de ahorro**), reduce $WDEL$ de `175.8 mm (16.1%)` a `28.5 mm (5.9%)`, reduce percolación extra de `481.3 mm` a `39.5 mm`, con **`0 h` de estrés**.
  * **Periodo completo de `test` (`Oct 2025 – Nov 2026`):** `IA_ML_MILP_24h` bombea `563.8 mm` vs. `1458.0 mm` del Baseline (**`+61.3%` de ahorro**), reduce $WDEL$ de `223.2 mm (15.3%)` a `30.7 mm (5.4%)`, reduce percolación extra de `719.4 mm` a `58.1 mm` y elimina el 100% del estrés hídrico (`0 h` vs. `270 h` del Baseline), quedando a solo `5.5 mm` del Oráculo teórico (`558.3 mm`).
  * **Artefactos generados:** `reports/tabla_comparativa_paso4.csv`, `reports/metricas_paso4_evaluacion.json`, 5 gráficos `reports/paso4_*.png` y `datasets/simulacion_final_test_ia.csv`.

---

## 5. Restricciones Técnicas para el Agente
* Mantener la consistencia horaria estricta (`UTC-4`, paso de 1 hora).
* No mezclar datos de `test` en el escalado, selección de hiperparámetros ni entrenamiento del modelo.
* Conservar el código modular (separar limpieza/simulador, entrenamiento ML, optimizador y evaluación/gráficos).