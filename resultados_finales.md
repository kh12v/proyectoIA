# Resultados Finales y Evaluación de Viabilidad — Optimización de Riego Agrícola con IA

**Estación de estudio:** Chumulco, Mulchén (Región del Biobío, Chile — Red Agrometeorológica INIA)  
**Periodo total analizado:** `01-09-2024 00:00` a `30-11-2026 23:00` (`19.704` horas continuas, `UTC-4`)  
**Partición temporal estricta (cero *data leakage*):**
* **`train`:** `2024-09-01` a `2025-09-30` (`9.480` horas; validación interna `TimeSeriesSplit`, 5 folds, `gap = 48h`).
* **`test`:** `2025-10-01` a `2026-11-30` (`10.224` horas = `14` meses; evaluación única fuera de muestra).

---

## 1. Resumen Ejecutivo y Veredicto de Viabilidad

> **Veredicto: SÍ — el sistema propuesto (`IA_ML_MILP_24h`) es técnica, agronómica y operativamente VIABLE.**

Evaluado en lazo cerrado sobre `14` meses de clima real fuera de muestra (`test`), el sistema completo (**Modelos ML Multi-Horizonte 24h + Optimizador MILP diario**) superó ampliamente al agricultor tradicional (`3 mm` a las `13:00` y `18:00` en `Oct–Mar`) en todos los indicadores clave:

| Indicador Clave (`IA_ML_MILP_24h` vs. `Baseline_Tradicional`) | Temporada de Riego (`Oct 25 – Mar 26`) | Periodo Completo `test` (`Oct 25 – Nov 26`) |
| :--- | :---: | :---: |
| **Agua total bombeada** | `483.0 mm` vs. `1092.0 mm` (**`-55.8%`**) | `563.8 mm` vs. `1458.0 mm` (**`-61.3%`**) |
| **Ahorro hídrico equivalente por hectárea** | **`6.090 m³/ha`** | **`8.942 m³/ha`** |
| **Pérdida por aire y viento ($WDEL$)** | `28.5 mm (5.9%)` vs. `175.8 mm (16.1%)` (**`-83.8%`**) | `30.7 mm (5.4%)` vs. `223.2 mm (15.3%)` (**`-86.2%`**) |
| **Percolación extra atribuible al riego** | `39.5 mm` vs. `481.3 mm` (**`-91.8%`**) | `58.1 mm` vs. `719.4 mm` (**`-91.9%`**) |
| **Horas de estrés hídrico ($S < 135\text{ mm}$)** | **`0 h`** vs. `0 h` | **`0 h`** vs. `270 h` (**`-100%`**) |
| **Horas activas de bomba** | `169 h` vs. `364 h` (**`-53.6%`**) | `217 h` vs. `486 h` (**`-55.3%`**) |
| **Brecha frente al Oráculo teórico** | `+5.2 mm` (`+1.09%`) | `+5.5 mm` (`+0.98%`) |

---

## 2. Resumen de Calidad de Datos y Simulación Física (Paso 1)

* **Integridad temporal:** `19.704` horas continuas con `0` saltos distintos de `1` hora y `0` valores `NaN`.
* **Saneamiento de sensores documentado:**
  * Imputación temporal (`limit=16h`) de `245` horas (`1.24%`) de humedad relativa en fallos nocturnos de oct–nov 2026 (trazadas en `hr_imputada`).
  * Filtro físico de radiación nocturna ($R_a = 0 \Rightarrow R_s = 0\text{ W/m}^2$): corrigió `602` horas (`80` con lecturas anómalas $> 5\text{ W/m}^2$, hasta `597.6 W/m²`, trazadas en `rad_corregida`).
* **Pruebas de calidad física:** **5/5 `OK`** (continuidad horaria, radiación nocturna `0.00 W/m²`, $ET_0$ enero `6.18` vs. julio `0.73 mm/día`, perfil horario de $WDEL$ consistente y cobertura de veranos `train`/`test`).

---

## 3. Resultados del Módulo Predictivo ML a 24 Horas (Paso 2)

### A. Selección Automática en Validación Interna (`train`: 5 folds, `gap = 48h`)
En ambos objetivos, la estrategia **Directo por horizonte (`24` modelos)** superó claramente a la estrategia **Unificado (`1` modelo)** y a la **Persistencia 24h**:

| Objetivo | Persistencia 24h (RMSE CV) | XGBoost Directo 24m | XGBoost Unificado 1m | HistGBM Directo 24m | HistGBM Unificado 1m | Ganador Automático |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| `et0_mm_h` | `0.0658` | `0.0560` | `0.0657` | **`0.0557`** | `0.0677` | **`HistGBM_Directo_24m`** (`+15.4%`) |
| `wdel_pct` | `4.3538` | **`3.7631`** | `4.3661` | `3.7716` | `4.3975` | **`XGBoost_Directo_24m`** (`+13.6%`) |

### B. Desempeño Fuera de Muestra en `test` (`10.200` orígenes = `244.800` puntos horarios)

| Variable Objetivo | Modelo | MAE Global | RMSE Global | $R^2$ Global | Bias | Mejora RMSE vs. Persistencia | $R^2$ Temp. Riego (`Oct–Mar`) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`et0_mm_h`** | `Persistencia_24h` | `0.0402` | `0.0799` | `0.8030` | — | — | — |
| **`et0_mm_h`** | **`HistGBM_Directo_24m`** | **`0.0308`** | **`0.0571`** | **`0.8992`** | `+0.0032` | **`+28.5%`** | **`0.8993`** |
| **`wdel_pct`** | `Persistencia_24h` | `3.1650` | `4.6967` | `0.4715` | — | — | — |
| **`wdel_pct`** | **`XGBoost_Directo_24m`** | **`2.5024`** | **`3.4259`** | **`0.7188`** | `+0.6631` | **`+27.1%`** | **`0.7313`** |

* **Estabilidad en horas 100% medidas** (excluyendo `hr_imputada` y `rad_corregida`): $R^2 = 0.8990$ en $ET_0$ y $R^2 = 0.7234$ en $WDEL$ (sin distorsión por imputación).
* **Calidad de ranking horario de $WDEL$ en temporada de riego (`242` días en `test`):**
  * Correlación de **Spearman diaria promedio:** **`0.8842`** (vs. `0.7987` Persistencia 24h).
  * $WDEL$ real de las **Top-2 horas elegidas por día:** Oráculo `2.70%` | **ML Ganador `3.28%`** (regret de solo **`+0.58 pp`**) | Persistencia 24h `4.36%` | Tradicional (`13:00` y `18:00`) `15.30%`.

![Error por horizonte en TEST](reports/paso2_error_por_horizonte_test.png)

---

## 4. Comparativa Final en Lazo Cerrado sobre `test` (Pasos 3 y 4)

Todas las estrategias se simularon sobre el clima **real** de `test` partiendo desde el mismo estado inicial $S_0 = 173.18\text{ mm}$ (cierre de `train`), con parámetros del optimizador MILP calibrados exclusivamente en `train` ($S_{\text{seg}} = 139.0\text{ mm}$, $S_{\text{techo}} = 165.0\text{ mm}$, $u_{\min} = 1.0\text{ mm}$, $u_{\max} = 5.0\text{ mm/h}$). El `Oraculo_MILP_24h` conoce $ET_0$ y $WDEL$ reales futuros pero **no** la lluvia futura ($\hat{P} = 0$), aislando de forma justa el error de los regresores ML.

### A. Ventana 1 — Temporada de Riego (`Oct 2025 – Mar 2026`, `4.368 h` / `182` días)
*(Comparación 100% justa en los 6 meses donde el agricultor tradicional opera).*

| Escenario | Agua bombeada (mm) | Volumen ($\text{m}^3/\text{ha}$) | Ahorro vs. Baseline | Pérdida $WDEL$ (mm / %) | Percolación extra (mm) | Horas estrés | $S_{\text{min}}$ (mm) | $S_{\text{final}}$ (mm) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `Sin_Riego` | `0.0` | `0` | `+100.0%` | `0.0 (0.0%)` | `0.0` | `3308 h` | `90.3` | `160.1` |
| `Baseline_Tradicional` | `1092.0` | `10.920` | `0.0%` | `175.8 (16.1%)` | `481.3` | `0 h` | `163.0` | `179.9` |
| **`IA_ML_MILP_24h`** | **`483.0`** | **`4.830`** | **`+55.8%`** | **`28.5 (5.9%)`** | **`39.5`** | **`0 h`** | **`137.3`** | `160.1` |
| `IA_ML_MILP_6h` | `487.9` | `4.879` | `+55.3%` | `33.4 (6.8%)` | `39.5` | `0 h` | `138.9` | `160.1` |
| `Persistencia24h_MILP_24h` | `484.5` | `4.845` | `+55.6%` | `30.1 (6.2%)` | `39.4` | `0 h` | `136.2` | `160.1` |
| `Oraculo_MILP_24h` | `477.8` | `4.778` | `+56.2%` | `24.8 (5.2%)` | `37.9` | `0 h` | `139.0` | `160.1` |

### B. Ventana 2 — Periodo Completo de `test` (`Oct 2025 – Nov 2026`, `10.224 h` / `14` meses)
*(Muestra el comportamiento bajo demanda en invierno `Abr–Sep 2026` y primavera `Oct–Nov 2026`).*

| Escenario | Agua bombeada (mm) | Volumen ($\text{m}^3/\text{ha}$) | Ahorro vs. Baseline | Pérdida $WDEL$ (mm / %) | Percolación extra (mm) | Horas estrés | $S_{\text{min}}$ (mm) | $S_{\text{final}}$ (mm) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `Sin_Riego` | `0.0` | `0` | `+100.0%` | `0.0 (0.0%)` | `0.0` | `5164 h` | `90.3` | `108.7` |
| `Baseline_Tradicional` | `1458.0` | `14.580` | `0.0%` | `223.2 (15.3%)` | `719.4` | `270 h` | `132.5` | `179.3` |
| **`IA_ML_MILP_24h`** | **`563.8`** | **`5.638`** | **`+61.3%`** | **`30.7 (5.4%)`** | **`58.1`** | **`0 h`** | **`137.3`** | `138.7` |
| `IA_ML_MILP_6h` | `570.5` | `5.705` | `+60.9%` | `37.3 (6.5%)` | `57.4` | `0 h` | `138.9` | `139.5` |
| `Persistencia24h_MILP_24h` | `565.2` | `5.652` | `+61.2%` | `32.3 (5.7%)` | `58.0` | `0 h` | `136.2` | `138.6` |
| `Oraculo_MILP_24h` | `558.3` | `5.583` | `+61.7%` | `26.8 (4.8%)` | `56.2` | `0 h` | `139.0` | `139.0` |

### C. Comportamiento en Meses de Transición e Invierno (`IA_ML_MILP_24h`)
* **Invierno (`Abr–Sep 2026`):** El calendario fijo dejó de regar el 31 de marzo y acumuló **`270 h` de estrés hídrico** en abril antes de las lluvias invernales. La IA bajo demanda aplicó apenas **`28.6 mm`** (`2.2%` $WDEL$) para eliminar esas `270 h` de estrés y permaneció apagada todo el invierno lluvioso.
* **Primavera (`Oct–Nov 2026`):** Con el suelo recargado tras el invierno (`179.0 mm`), el Baseline bombeó `366.0 mm` (percolando `227.4 mm` inútilmente). La IA esperó hasta consumir la reserva natural y bombeó solo **`52.2 mm`** (**`+85.7%` de ahorro**) con **`0.0 mm`** de percolación extra y **`0 h`** de estrés.
* **Desplazamiento horario automático:** El **`99.6%`** (`561.8` de `563.8 mm`) del agua bombeada por `IA_ML_MILP_24h` se concentró en la madrugada (**`01:00` a `07:00`**, con pico a las `05:00` con `179.5 mm`) y **`0.0 mm`** entre las `11:00` y las `23:00`.

![Comparativa de escenarios en TEST](reports/paso4_comparativa_barras_test.png)
![Evolución de humedad del suelo](reports/paso4_evolucion_suelo_test.png)
![Distribución horaria del riego](reports/paso4_distribucion_horaria_riego.png)

---

## 5. Análisis Crítico de Viabilidad: Fortalezas, Ablación y Limitaciones

### A. Por qué SÍ es viable
1. **Impacto hídrico y energético contundente:** Ahorro verificado de **`55.8%`** en temporada estival y **`61.3%`** en 14 meses completos, con **`55.3%` menos horas de bombeo** (ahorro directo en electricidad/combustible y desgaste de bomba) y **`0` horas de estrés hídrico**.
2. **Realismo hidráulico y baja latencia:** El solver MILP (HiGHS) respetó estrictamente $u_{\min} = 1.0\text{ mm}$ (`0` micro-riegos) y $u_{\max} = 5.0\text{ mm/h}$, ejecutándose en solo **`12.1 ms` por día** en una CPU estándar (sin necesidad de GPU ni servicios en la nube).
3. **Robustez frente al error de predicción:** El margen de seguridad $\Delta_{\text{seg}} = 4.0\text{ mm}$ calibrado exclusivamente en `train` mantuvo la humedad mínima real en **`137.31 mm`** (`> 2.3 mm` por encima del umbral de estrés `135.0 mm`) durante los 14 meses de `test`.
4. **Simplicidad operativa (`24h` supera a `6h`):** La planificación diaria a las `00:00` superó a la replanificación MPC cada `6h` tanto en `train` como en `test` (`563.8` vs. `570.5 mm`, `5.4%` vs. `6.5%` $WDEL$ y `217` vs. `265` horas de bomba), evitando pulsos correctivos en horas vespertinas más ventosas.

### B. Lectura honesta de la ablación (¿Cuánto aporta el ML vs. el Optimizador MILP?)
* La **mayor fracción del ahorro** frente al agricultor tradicional proviene de reemplazar el calendario fijo por **control basado en balance hídrico del suelo + optimización MILP** (`Persistencia24h_MILP_24h` ya logra `+61.2%` de ahorro).
* El **módulo ML** aporta una mejora consistente y medible por encima de la persistencia:
  * Reduce el error horario de pronóstico en **`+28.5%`** ($ET_0$) y **`+27.1%`** ($WDEL$), elevando el Spearman diario de ranking horario de `0.799` a **`0.884`**.
  * Reduce el agua evaporada/arrastrada ($WDEL$) de `32.3 mm (5.7%)` a **`30.7 mm (5.4%)`**, acerca el consumo a **`0.98%` del Oráculo teórico** y ofrece un mayor colchón real ante días de calor súbito (`S_min = 137.31 mm` vs. `136.23 mm` en Persistencia).

### C. Condiciones y próximos pasos para llevarlo a campo real (Producción)
Aunque el prototipo está plenamente validado en simulación física sobre datos reales de Chumulco, su despliegue en un predio comercial requiere considerar 4 puntos:
1. **Retroalimentación real del suelo:** Reemplazar la planta simulada FAO-56 por sensores de humedad de suelo (sondas capacitivo/FDR o tensiómetros) o calibración periódica del balance para corregir derivas del modelo de suelo.
2. **Coeficiente de cultivo dinámico ($K_c$):** Pasar de un $K_c = 0.85$ constante a una curva fenológica específica del cultivo objetivo (etapas inicial, desarrollo, media y final).
3. **Integración de pronóstico de precipitación:** Conectar un pronóstico de lluvia a 24–72h (ej. Open-Meteo / DMC) permitiría postergar riegos antes de frentes lluviosos y reducir aún más la percolación residual (`58.1 mm`).
4. **Monitoreo automático de fallos de sensores:** Como demostraron las anomalías de humedad relativa y piranómetro en oct–nov 2026, el módulo de validación física y saneamiento de datos (`main.py`) debe mantenerse activo en tiempo real antes de cada inferencia.

---

## 6. Conclusión Final
El sistema **`IA_ML_MILP_24h` es plenamente viable** como solución de planificación horaria de riego agrícola: combina un modelo tabular liviano y preciso (`HistGBM_Directo_24m` + `XGBoost_Directo_24m`), un optimizador matemático exacto y ultrarrápido (`MILP HiGHS`, `12 ms/día`) y un protocolo libre de *data leakage*, logrando reducir más de la **mitad del consumo de agua (`55.8%–61.3%`)** y eliminar el **`100%` del estrés hídrico** sin requerir hardware especializado.
