# Plan Técnico — Paso 4: Simulación en Lazo Cerrado y Comparativa Final (`test`)

Este documento registra el protocolo de evaluación final fuera de muestra (**Paso 4**), implementado en `evaluate.py`, para medir el desempeño real del sistema completo (**Módulo Predictivo ML del Paso 2 + Motor de Optimización MILP del Paso 3**) sobre la planta física real de la Estación Chumulco (`main.py`).

---

## 1. Principios de Rigor y Comparación Justa
1. **Evaluación única sin ajuste posterior:** No se modifica ningún hiperparámetro del modelo ML ni del optimizador MILP a partir de los resultados de `test` (cero *data leakage*).
2. **Condición inicial idéntica ($S_0 = 173.18\text{ mm}$):** Todas las estrategias inician el `2025-10-01 00:00` exactamente con la humedad del suelo al cierre de `train` (`2025-09-30 23:00`).
3. **Misma planta física real:** Todas las decisiones de riego se simulan con la precipitación, $ET_0$ y $WDEL$ reales observados en `test`, validando equivalencia exacta (`atol=1e-9`) contra `simular_balance_suelo()` de `main.py`.
4. **Oráculo justo sin conocimiento de lluvia futura:** El escenario `Oraculo_MILP_24h` recibe $ET_0$ y $WDEL$ futuros reales, pero asume $\hat{P} = 0$ al planificar (igual que la IA), aislando exclusivamente el impacto del error de predicción de los regresores ML.

---

## 2. Escenarios Evaluados (6 Estrategias)
1. **`Sin_Riego`:** Contrafactual sin intervención humana; establece la percolación natural por lluvia y el estrés base.
2. **`Baseline_Tradicional`:** Agricultor tradicional (`3.0 mm` a las `13:00` y `18:00` hrs durante `Oct–Mar`).
3. **`IA_ML_MILP_24h`:** Sistema principal propuesto (Predicciones ML del Paso 2 + MILP con planificación diaria `paso_replanificacion_h = 24`).
4. **`IA_ML_MILP_6h`:** Variante MPC (Predicciones ML del Paso 2 + MILP con replanificación cada `6` horas).
5. **`Persistencia24h_MILP_24h`:** Ablación del modelo ML (mismo MILP `24h` alimentado con pronóstico de persistencia de 24 horas).
6. **`Oraculo_MILP_24h`:** Cota teórica superior (mismo MILP `24h` alimentado con $ET_0$ y $WDEL$ reales futuros, sin lluvia futura).

---

## 3. Ventanas de Evaluación y Métricas
Debido a que el optimizador opera **bajo demanda todo el año** mientras `Baseline_Tradicional` riega solo en `Oct–Mar`, todas las tablas comparativas se entregan en **dos ventanas explícitas**:
1. **Temporada de riego completa (`Oct 2025 – Mar 2026`):** `2025-10-01 00:00` a `2026-03-31 23:00` (`4.368` horas = `182` días), para una comparación 100% justa frente al agricultor tradicional.
2. **Periodo completo de `test` (`Oct 2025 – Nov 2026`):** `2025-10-01 00:00` a `2026-11-30 23:00` (`10.224` horas = `14` meses), mostrando además el comportamiento bajo demanda durante el invierno (`Abr–Sep 2026`) y transición (`Oct–Nov 2026`).

### Métricas reportadas
* Agua total bombeada (`mm` y $\text{m}^3/\text{ha}$) y ahorro porcentual frente a `Baseline_Tradicional`.
* Pérdida por evaporación y arrastre de viento ($WDEL$ en `mm` y `%` sobre agua bombeada).
* Percolación extra atribuible al riego (restando `Sin_Riego`, en `mm`).
* Horas totales de estrés hídrico ($S(t) < 135.0\text{ mm}$), humedad mínima alcanzada y humedad final de cierre.
* Indicadores hidráulicos: horas activas de riego, lámina mínima/máxima por evento y verificación de `0` micro-riegos (`< 1.0 mm`).

---

## 4. Artefactos Generados por `evaluate.py`
* `reports/tabla_comparativa_paso4.csv`: tabla resumen de los 6 escenarios en ambas ventanas.
* `reports/metricas_paso4_evaluacion.json`: métricas detalladas, sub-periodos (`Invierno Abr–Sep`, `Primavera Oct–Nov`) y estadísticas del solver.
* `datasets/simulacion_final_test_ia.csv`: serie horaria completa del sistema principal `IA_ML_MILP_24h` en `test`.
* 5 gráficos en `reports/`:
  1. `paso4_comparativa_barras_test.png`
  2. `paso4_evolucion_suelo_test.png`
  3. `paso4_agua_acumulada_y_perdidas.png`
  4. `paso4_distribucion_horaria_riego.png`
  5. `paso4_zoom_verano_pico.png`

---

## 5. Resultados Finales Verificados en `test` (Paso 4 Completado)

Ejecución realizada con `python evaluate.py` desde la condición inicial común $S_0 = 173.18\text{ mm}$ (`atol=1e-9` verificado contra `simular_balance_suelo()` de `main.py`, `0` micro-riegos `< 1.0 mm` en todas las estrategias MILP):

### Ventana 1: Temporada de Riego (`Oct 2025 – Mar 2026`, `4.368 h` / `182` días)

| Escenario | Agua bombeada (mm) | Ahorro vs. Baseline | Pérdida $WDEL$ (mm / %) | Percolación extra (mm) | Horas estrés | $S_{\text{final}}$ (mm) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `Sin_Riego` | `0.0` | `+100.0%` | `0.0 (0.0%)` | `0.0` | `3308 h` | `160.1` |
| `Baseline_Tradicional` | `1092.0` | `0.0%` | `175.8 (16.1%)` | `481.3` | `0 h` | `179.9` |
| **`IA_ML_MILP_24h`** | **`483.0`** | **`+55.8%`** | **`28.5 (5.9%)`** | **`39.5`** | **`0 h`** | `160.1` |
| `IA_ML_MILP_6h` | `487.9` | `+55.3%` | `33.4 (6.8%)` | `39.5` | `0 h` | `160.1` |
| `Persistencia24h_MILP_24h` | `484.5` | `+55.6%` | `30.1 (6.2%)` | `39.4` | `0 h` | `160.1` |
| `Oraculo_MILP_24h` | `477.8` | `+56.2%` | `24.8 (5.2%)` | `37.9` | `0 h` | `160.1` |

### Ventana 2: Periodo Completo de `test` (`Oct 2025 – Nov 2026`, `10.224 h` / `14` meses)

| Escenario | Agua bombeada (mm) | Ahorro vs. Baseline | Pérdida $WDEL$ (mm / %) | Percolación extra (mm) | Horas estrés | $S_{\text{final}}$ (mm) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `Sin_Riego` | `0.0` | `+100.0%` | `0.0 (0.0%)` | `0.0` | `5164 h` | `108.7` |
| `Baseline_Tradicional` | `1458.0` | `0.0%` | `223.2 (15.3%)` | `719.4` | `270 h` | `179.3` |
| **`IA_ML_MILP_24h`** | **`563.8`** | **`+61.3%`** | **`30.7 (5.4%)`** | **`58.1`** | **`0 h`** | `138.7` |
| `IA_ML_MILP_6h` | `570.5` | `+60.9%` | `37.3 (6.5%)` | `57.4` | `0 h` | `139.5` |
| `Persistencia24h_MILP_24h` | `565.2` | `+61.2%` | `32.3 (5.7%)` | `58.0` | `0 h` | `138.6` |
| `Oraculo_MILP_24h` | `558.3` | `+61.7%` | `26.8 (4.8%)` | `56.2` | `0 h` | `139.0` |

### Conclusiones Clave
* **Ahorro masivo sin estrés hídrico:** `IA_ML_MILP_24h` ahorra **`55.8%`** de agua (`609.0 mm` = `6.090 m³/ha`) en la temporada `Oct 2025 – Mar 2026` y **`61.3%`** (`894.2 mm` = `8.942 m³/ha`) en los 14 meses de `test`, reduciendo las horas de estrés de `270 h` a **`0 h`**.
* **Colapso de pérdidas por evaporación/viento y percolación:** En `test` completo, $WDEL$ cae de `223.2 mm (15.3%)` a **`30.7 mm (5.4%)`** (`-86.2%`) y la percolación extra de `719.4 mm` a **`58.1 mm`** (`-91.9%`). En primavera (`Oct–Nov 2026`), la IA logra `0.0 mm` de percolación extra (`+85.7%` ahorro).
* **Operación inteligente bajo demanda en invierno (`Abr–Sep 2026`):** La IA aplicó únicamente `28.6 mm` (con `2.2%` $WDEL$) para evitar las `270 h` de estrés que sufrió el calendario fijo en transición otoñal, permaneciendo apagada durante los meses lluviosos.
* **Cercanía al Oráculo y superioridad de `24h` sobre `6h`:** `IA_ML_MILP_24h` queda a solo **`5.5 mm`** (`0.98%`) del Oráculo teórico (`558.3 mm`), supera a `Persistencia24h_MILP_24h` (menor bombeo y menor $WDEL$) y confirma en `test` la ventaja de planificación diaria `24h` sobre `6h` MPC.

