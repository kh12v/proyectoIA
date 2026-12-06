# Plan Técnico — Paso 2: Modelo Predictivo Multi-Horizonte (24h)

Este documento registra formalmente el diseño, las decisiones técnicas y las justificaciones metodológicas del **Paso 2 (Módulo Predictivo ML)** del sistema de optimización de riego agrícola para la Estación Chumulco.

---

## 1. Objetivo del Módulo Predictivo
En cualquier instante horario $t$ (conociendo únicamente observaciones hasta $t$ inclusive), predecir la trayectoria horaria de las próximas **24 horas** ($h \in \{1, 2, \dots, 24\}$) para dos variables físicas clave que alimentarán al **Paso 3 (Motor de Optimización)**:

1. **Evapotranspiración de referencia horaria:** $\widehat{ET}_0(t+1), \dots, \widehat{ET}_0(t+24)$ ($\text{mm/h}$) — determina cuánta agua demandará el cultivo y cuánto descenderá la humedad del suelo $S(t)$.
2. **Pérdida por evaporación y arrastre de viento:** $\widehat{WDEL}(t+1), \dots, \widehat{WDEL}(t+24)$ ($\%$) — determina qué horas dentro de las próximas 24h minimizan el desperdicio al regar por aspersión.

### ¿Por qué entrenar sobre todos los orígenes horarios $t$ y no solo a las `00:00`?
* Multiplica por $24\times$ el tamaño efectivo del conjunto de entrenamiento (`9.384` ventanas en `train` frente a solo `~391` días si se entrenara únicamente a medianoche).
* Permite que el optimizador del Paso 3 opere tanto con **planificación diaria** (evaluando en $t = \text{00:00}$) como con **horizonte móvil / MPC** (replanificando cada bloque horario o cada hora).

---

## 2. Evidencia Estadística Previa (Calculada Exclusivamente en `train`)
Sobre `split == 'train'` (`9.480` horas, `2024-09-01 00:00` a `2025-09-30 23:00`):

* **`et0_mm_h`:** media `0.1256 mm/h`, desv. est. `0.1834`, mediana `0.0338`, p95 `0.5672`, máx `0.8767`, `28.3%` de ceros.
  * Autocorrelación: lag `1h = 0.955`, `12h = -0.313`, **`24h = 0.919`**, **`48h = 0.903`**, **`72h = 0.896`**.
  * **Baseline de Persistencia 24h en `train`:** `MAE = 0.0387 mm/h`, `RMSE = 0.0739 mm/h`.
* **`wdel_pct`:** media `8.66%`, desv. est. `6.65%`, mediana `7.80%`, p95 `19.87%`, máx `26.66%` (acotado físicamente en `[1.0%, 60.0%]`).
  * Autocorrelación: lag `1h = 0.961`, **`24h = 0.763`**, **`48h = 0.721`**, **`72h = 0.714`**.
  * **Baseline de Persistencia 24h en `train`:** `MAE = 3.20%`, `RMSE = 4.58%`.

**Implicaciones directas para el diseño:**
1. La señal más fuerte a 24h es la combinación del **ciclo solar determinístico** ($R_a(t+h)$) con el **mismo horario de los últimos 1–3 días** ($t+h-24$, $t+h-48$, $t+h-72$) y la **inercia reciente** en $t$.
2. Todo modelo ML debe demostrar una mejora clara y consistente frente a la **Persistencia 24h** ($\hat{y}(t+h) = y(t+h-24)$).

---

## 3. Protocolo Estricto Anti-*Data Leakage*

1. **Exclusión absoluta de columnas del simulador de riego:**
   Las columnas generadas por la política de riego baseline (`etc_mm_h`, `eta_mm_h`, `riego_bruto_mm`, `riego_ef_mm`, `perdida_wdel_mm`, `percolacion_*`, `suelo_mm`, `en_estres`, `eficiencia_riego`) **nunca** se usan como *features*.
2. **Frontera exacta `train` $\to$ `test` (`2025-09-30 23:00` $\to$ `2025-10-01 00:00`):**
   * **Orígenes de entrenamiento (`train`):** desde `2024-09-04 00:00` (tras 72h de historial mínimo) hasta **`2025-09-29 23:00`** (`9.384` orígenes). Se descartan las últimas 24 horas de septiembre como orígenes de entrenamiento para garantizar que **ningún target $t+h$ caiga dentro de `test`** (`max(train_origin) + 24h < min(test_origin)`).
   * **Orígenes de evaluación (`test`):** desde **`2025-10-01 00:00`** hasta **`2026-11-29 23:00`** (`10.200` orígenes). Los primeros 3 días de `test` utilizan legítimamente los *lags* pasados de finales de septiembre de 2025 (historial real previo disponible en producción).
3. **Validación temporal interna dentro de `train` con embargo (`gap = 48h`):**
   * Toda comparación de arquitecturas y selección automática del modelo ganador se realiza mediante **`TimeSeriesSplit(n_splits=5, gap=48)`** exclusivamente dentro de los orígenes de `train`.
   * El embargo de `48` horas (el doble del horizonte de 24h) impide solapamiento de targets entre el fin del fold de entrenamiento y el inicio del fold de validación, y al ser 5 folds expansivos a lo largo de 13 meses evalúa tanto verano como invierno dentro de `train`.
   * El conjunto `test` permanece **intacto** hasta que la arquitectura ganadora ha sido seleccionada y reentrenada con el 100% de `train`.
4. **Trazabilidad de horas imputadas/corregidas:**
   * Las banderas `hr_imputada` y `rad_corregida` no se usan como *features* predictivas (para evitar sesgo por distinta frecuencia entre `train` y `test`), pero las métricas finales en `test` se reportan tanto **globales** como **excluyendo horas con `hr_imputada` o `rad_corregida`**.

---

## 4. Ingeniería de Características (`features.py`)

Todas las *features* son estrictamente causales ($\le t$) o puramente astronómicas/calendario determinísticas:

### A. Features en el origen $t$ (`X_base`)
* **Estado meteorológico actual ($t$):** `temp_c`, `hr_pct`, `rad_wm2`, `viento_ms`, `rafaga_kmh`, `precip_mm`, `vpd_kpa`, `et0_mm_h`, `wdel_pct` y dirección de viento descompuesta vectorialmente (`dir_sin`, `dir_cos`).
* **Rezagos de corto y mediano plazo:** lags `1, 3, 6, 12, 24` horas para `et0_mm_h`, `wdel_pct`, `temp_c`, `hr_pct`, `rad_wm2`, `viento_ms`, `vpd_kpa`.
* **Tendencias recientes (deltas):** cambios `1h`, `3h` y `24h` en `temp_c`, `hr_pct`, `viento_ms`, `et0_mm_h` y `wdel_pct` para capturar entradas de frentes, cambios de viento y evolución térmica.
* **Estadísticos móviles causales (`rolling` hacia atrás):**
  * Ventanas `6h` y `24h`: media y desviación estándar de `temp_c`, `hr_pct`, `viento_ms`, `et0_mm_h`, `wdel_pct`; máximos en `24h` de `temp_c`, `rad_wm2`, `viento_ms`, `et0_mm_h`, `wdel_pct` y mínimos en `24h` de `hr_pct` y `temp_c`.
  * Precipitación reciente: acumulados en `6h`, `24h`, `72h`, indicador binario de lluvia en últimas 24h y horas transcurridas desde la última lluvia (acotado a `168h`).
* **Astronomía y claridad atmosférica reciente:**
  * Radiación extraterrestre en $t$: $R_a(t)$ (vía `calcular_ra_horario()` de `main.py`).
  * Índice de claridad reciente ($K_t$): razón entre radiación solar acumulada y radiación extraterrestre acumulada en las últimas `24h` (`kt_24h`), acotada a `[0, 1]`, que cuantifica la nubosidad sin usar datos futuros.
* **Variables cíclicas en $t$:** `hora_sin`, `hora_cos` (periodo `24h`) y `doy_sin`, `doy_cos` (periodo `365.25` días).

### B. Features alineadas al horizonte objetivo $t+h$ (100% causales)
Para cada horizonte $h \in \{1, \dots, 24\}$, se incorporan variables conocidas con exactitud en el instante $t$:
* **Geometría solar y calendario exactos en $t+h$:** `ra_target = Ra(t+h)`, `hora_target_sin`, `hora_target_cos`, `doy_target_sin`, `doy_target_cos`.
* **Mismo horario de días anteriores (estrictamente $\le t$ porque $t + h - 24 \le t$):**
  * `et0_same_h_1d`, `et0_same_h_2d`, `et0_same_h_3d` ($t+h-24$, $t+h-48$, $t+h-72$)
  * `wdel_same_h_1d`, `wdel_same_h_2d`, `wdel_same_h_3d`
  * `temp_same_h_1d`, `hr_same_h_1d`, `rad_same_h_1d`, `viento_same_h_1d`, `vpd_same_h_1d`
* En la estrategia unificada se añade además el entero `horizonte_h` $\in \{1, \dots, 24\}$.

---

## 5. Familias de Modelos, Estrategias Multi-Horizonte y Selección Automática (`train_ml.py`)

Se omite explícitamente Deep Learning (LSTM) para mantener una arquitectura tabular rápida, reproducible y de alto desempeño en CPU. Para cada variable objetivo (`et0_mm_h` y `wdel_pct`) de manera independiente, se evalúan en **validación temporal interna (`5` folds con `gap=48h` dentro de `train`)**:

1. **Baseline 0 — `Persistencia_24h`:** $\hat{y}(t+h) = y(t+h-24)$.
2. **Estrategia A — Directo por Horizonte (`24` modelos independientes por variable, uno para cada $h = 1 \dots 24$):**
   * `XGBoost_Directo_24m` (`XGBRegressor`, `tree_method="hist"`)
   * `HistGBM_Directo_24m` (`HistGradientBoostingRegressor` de `scikit-learn`)
   * *Ventaja:* cada modelo se especializa exclusivamente en la estructura de error de su horizonte $h$ sin acumulación recursiva.
3. **Estrategia B — Directo Unificado (`1` modelo único por variable en formato largo $(t, h)$):**
   * `XGBoost_Unificado_1m` (`XGBRegressor`, `tree_method="hist"`)
   * `HistGBM_Unificado_1m` (`HistGradientBoostingRegressor`)
   * *Ventaja:* comparte estructura estadística entre horizontes vecinos usando `horizonte_h`, `ra_target` y las features del mismo horario de días previos, generando un modelo mucho más compacto.

**Regla de selección automática:**
* Para `et0_mm_h` y para `wdel_pct` por separado, el script selecciona automáticamente el candidato (familia + estrategia) con **menor `RMSE` promedio en los 5 folds de validación interna dentro de `train`** (desempate por `MAE`).
* Solo los dos ganadores seleccionados se reentrenan sobre el 100% de los orígenes de `train` (`9.384` filas) y se evalúan **una única vez** en `test`.

### Post-procesamiento físico
* $\widehat{ET}_0(t+h)$: recortado a $\ge 0.0\text{ mm/h}$ (no se fuerza a cero de noche porque en FAO-56 la evaporación nocturna aerodinámica con viento y $VPD > 0$ es real).
* $\widehat{WDEL}(t+h)$: recortado al rango físico de Playán `[1.0%, 60.0%]`.

---

## 6. Métricas de Evaluación y Artefactos de Salida

En `split == 'test'` (`10.200` orígenes, `2025-10-01` a `2026-11-29`), se reportarán:
1. **Métricas de regresión globales y en Temporada de Riego (Oct–Mar):** `MAE`, `RMSE`, `R²`, `Bias` (sesgo medio $\overline{\hat{y}-y}$) y `% mejora` respecto a `Persistencia_24h`.
2. **Métricas solo en horas 100% medidas** (excluyendo `hr_imputada` y `rad_corregida`) para verificar estabilidad.
3. **Curva de error por horizonte:** desglose para $h = 1, 3, 6, 12, 18, 24$.
4. **Calidad de decisión para `wdel_pct` (puente directo al Paso 3):** en orígenes diarios (`00:00`) de temporada de riego:
   * Correlación de **Spearman diaria** entre el ranking horario real y predicho de `wdel_pct`.
   * **Regret de $WDEL$ (Top-2 mejores horas del día):** diferencia entre el $WDEL$ real de las 2 horas seleccionadas según $\widehat{WDEL}$ frente al óptimo perfecto (oráculo) y frente al horario tradicional (`13:00` y `18:00`).

### Artefactos generados por el Paso 2
* Código modular: `features.py` y `train_ml.py`.
* Modelos entrenados: `models/modelo_et0.joblib`, `models/modelo_wdel.joblib`, `models/metadata_modelos.json`.
* Predicciones en `test` (insumo para Pasos 3 y 4): `datasets/predicciones_ml_test.csv`.
* Reporte numérico y gráficos diagnósticos: `reports/metricas_paso2_ml.json` y gráficos `.png` en `reports/`.

---

## 7. Resultados Verificados de Ejecución (Paso 2 Completado)

Ejecución realizada con `python train_ml.py` (`9.385` orígenes en `train`, `10.200` orígenes en `test`, `117–118` features causales, `TimeSeriesSplit(n_splits=5, gap=48)` dentro de `train`, **cero *data leakage***):

### A. Selección Automática en Validación Interna (`train`)
En ambos objetivos la estrategia **Directo por horizonte (`24` modelos)** superó claramente a la estrategia **Unificado (`1` modelo)** y al baseline de **Persistencia 24h**:

| Objetivo | Persistencia 24h (RMSE CV) | XGBoost Directo 24m | XGBoost Unificado 1m | HistGBM Directo 24m | HistGBM Unificado 1m | Ganador Automático |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| `et0_mm_h` | `0.0658` | `0.0560` | `0.0657` | **`0.0557`** | `0.0677` | **`HistGBM_Directo_24m`** (`+15.4%`) |
| `wdel_pct` | `4.3538` | **`3.7631`** | `4.3661` | `3.7716` | `4.3975` | **`XGBoost_Directo_24m`** (`+13.6%`) |

### B. Evaluación Final Fuera de Muestra en `test` (`244.800` predicciones horarias)
* **`et0_mm_h` (`HistGBM_Directo_24m`):**
  * **Global:** `MAE = 0.0308 mm/h`, `RMSE = 0.0571 mm/h`, **`R² = 0.8992`**, `Bias = +0.0032 mm/h` (**+23.4% MAE / +28.5% RMSE** vs. Persistencia 24h).
  * **Temporada de riego (Oct–Mar):** `MAE = 0.0379`, `RMSE = 0.0667`, `R² = 0.8993` (`+29.7%` RMSE vs. Persistencia).
  * **Solo horas 100% medidas:** `MAE = 0.0318`, `RMSE = 0.0582`, `R² = 0.8990`.
  * **Degradación por horizonte (`RMSE`):** `h=1h: 0.0291 (R²=0.974)` $\to$ `h=6h: 0.0522 (R²=0.916)` $\to$ `h=12h: 0.0581 (R²=0.896)` $\to$ `h=24h: 0.0662 (R²=0.865)`.
* **`wdel_pct` (`XGBoost_Directo_24m`):**
  * **Global:** `MAE = 2.50%`, `RMSE = 3.43%`, **`R² = 0.7188`**, `Bias = +0.66 pp` (**+20.9% MAE / +27.1% RMSE** vs. Persistencia 24h).
  * **Temporada de riego (Oct–Mar):** `MAE = 2.45%`, `RMSE = 3.36%`, `R² = 0.7313` (`+26.8%` RMSE vs. Persistencia).
  * **Solo horas 100% medidas:** `MAE = 2.48%`, `RMSE = 3.41%`, `R² = 0.7234`.
  * **Degradación por horizonte (`RMSE`):** `h=1h: 1.31% (R²=0.959)` $\to$ `h=6h: 3.09% (R²=0.771)` $\to$ `h=12h: 3.56% (R²=0.696)` $\to$ `h=24h: 3.95% (R²=0.626)`.

### C. Calidad de Ranking Diario de `wdel_pct` en Temporada de Riego (`test`, `242` días)
* **Correlación de Spearman diaria promedio:** **`0.8842`** (vs. `0.7987` en Persistencia 24h).
* **$WDEL$ real promedio de las Top-2 horas elegidas por día:**
  * Oráculo (óptimo perfecto): `2.70%`
  * **ML Ganador (`XGBoost_Directo_24m`):** **`3.28%`** (regret de solo **`+0.58 pp`** frente al oráculo).
  * Persistencia 24h: `4.36%` (regret de `+1.66 pp`).
  * Agricultor tradicional (`13:00` y `18:00`): `15.30%` (**ahorro potencial directo de `12.02 pp`** de pérdida por evaporación/viento).

