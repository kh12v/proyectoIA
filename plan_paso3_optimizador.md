# Plan Técnico — Paso 3: Motor de Optimización de Horarios de Riego (MILP)

Este documento registra formalmente el diseño matemático, las restricciones agronómicas y las decisiones de implementación del **Paso 3 (Motor de Optimización de Horarios de Riego)** implementado en `optimizer.py`.

---

## 1. Objetivo y Principios de Diseño
Dado el estado real actual de humedad del suelo $S(t)$ y el pronóstico de las próximas $H = 24$ horas ($\widehat{ET}_0(t+1 \dots t+24)$ y $\widehat{WDEL}(t+1 \dots t+24)$ generado por el Paso 2), decidir **en qué horas exactas y qué lámina bruta de agua bombear** ($u_1, \dots, u_{24}$ en $\text{mm/h}$) para:

1. **Minimizar el agua total bombeada** (lo que concentra el riego en las horas con menor pérdida predicha $\widehat{WDEL}$).
2. **Mantener $0$ horas de estrés hídrico** ($S(t) \ge S_{\text{umbral}} = 135.0\text{ mm}$) absorbiendo la incertidumbre de predicción del modelo ML.
3. **Eliminar la percolación extra causada por riego**, dejando capacidad libre en el suelo para capturar lluvias inesperadas.
4. **Respetar restricciones hidráulicas realistas** de riego por aspersión (evitando micro-riegos artificiales mediante variables binarias de encendido en MILP).

---

## 2. Calibración Física y Estadística (Exclusivamente en `train`, Cero *Data Leakage*)

Todos los parámetros del optimizador se fijaron **a priori** usando únicamente física del suelo y estadísticas de `split == 'train'` (`2024-09-01` a `2025-09-30`), sin tocar `test`:

* **Demanda observada en `train` (Oct–Mar):** $ET_c = 0.85 \cdot ET_0$ diaria promedia `4.16 mm/día` (`p90 = 5.66`, `p99 = 6.45`, máx `7.35 mm/día`).
* **Calibración del margen de seguridad anti-estrés ($\Delta_{\text{seg}} = 4.0\text{ mm}$):**
  * En `train` (Oct–Mar), los saltos diarios de $ET_c$ (día real vs. día anterior) tienen `std = 1.13 mm`, `p95 = 1.91 mm`, `p99 = 2.51 mm` y máximo absoluto `3.33 mm`.
  * A partir del `RMSE` de validación interna en `train` para `HistGBM_Directo_24m` (`0.0557 mm/h`), una cota conservadora $3\sigma$ de incertidumbre acumulada en 24h es $3 \times 24 \times 0.85 \times 0.0557 = 3.41\text{ mm}$.
  * Fijar $\Delta_{\text{seg}} = 4.0\text{ mm}$ $\implies$ **$S_{\text{seg}} = 139.0\text{ mm}$** cubre holgadamente tanto el peor salto diario de `train` como la cota $3\sigma$ sin inflar innecesariamente el volumen bombeado.
* **Techo operativo con reserva para lluvia ($S_{\text{techo}} = 165.0\text{ mm}$):**
  * Al quedar `15.0 mm` por debajo de Capacidad de Campo ($S_{\max} = 180.0\text{ mm}$), el suelo conserva capacidad libre para absorber lluvias inesperadas sin percolar.
* **Restricciones hidráulicas de aspersión (MILP):**
  * Lámina mínima por evento de riego: $u_{\min} = 1.0\text{ mm}$ (impide micro-riegos irreales).
  * Tasa máxima horaria de aspersión: $u_{\max} = 5.0\text{ mm/h}$.
  * Máximo de horas de riego en una ventana de 24h: `max_horas_riego_dia = 4` (hasta `20 mm/día`, muy superior a la demanda pico `7.35 mm/día`, manteniendo agendas limpias).
* **Operación bajo demanda todo el año:**
  * El optimizador no se restringe por calendario: si el suelo tiene humedad suficiente (ej. invierno lluvioso o inicio de octubre tras lluvias), decide automáticamente `0 mm`; si ocurre un periodo seco en abril o septiembre, protege al cultivo.
  * Para una comparación 100% justa frente al agricultor tradicional (`Oct–Mar`), en el **Paso 4** se reportarán métricas tanto en el **periodo completo de `test`** como en la **ventana específica `Oct–Mar`**.
* **Alineación justa del estado inicial en `test`:**
  * Al cierre de `train` (`2025-09-30 23:00`), el suelo termina en **`173.18 mm`** (idéntico en baseline y sin riego). Todas las estrategias del Paso 4 iniciarán el `2025-10-01 00:00` en `S_0 = 173.18 mm`.

---

## 3. Formulación Matemática Exacta (MILP — `scipy.optimize.milp` / HiGHS)

En cada ciclo de decisión $t$, dado $s_{\text{actual}} = S(t)$, $\widehat{ET}_{c,i} = K_c \cdot \widehat{ET}_0(t+i+1)$ y $\hat{\eta}_i = 1 - \widehat{WDEL}(t+i+1)/100$ para $i \in \{0, \dots, H-1\}$ (asumiendo $\hat{P}_i = 0$ por ausencia de pronóstico de lluvia):

### Atajo óptimo exacto (sin invocar solver)
Si la trayectoria sin riego $s_i^{\text{libre}} = s_{\text{actual}} - \sum_{k=0}^{i} \widehat{ET}_{c,k}$ cumple $\min_i s_i^{\text{libre}} \ge S_{\text{seg}}$, la solución globalmente óptima es $u_i = 0 \; \forall i$.

### Variables de decisión ($4H$ variables; `96` para $H = 24$)
* $u_i \in [0, u_{\max}]$: lámina bruta bombeada en la hora $i$ ($\text{mm}$).
* $s_i \in [0, S_{\text{techo,ef}}]$: humedad proyectada al cierre de la hora $i$, con $S_{\text{techo,ef}} = \max(S_{\text{techo}}, s_{\text{actual}})$ para garantizar factibilidad si el suelo parte por encima de $S_{\text{techo}}$ tras lluvia natural.
* $\xi_i \ge 0$: holgura de seguridad bajo $S_{\text{seg}}$ (garantiza factibilidad incluso si $s_{\text{actual}}$ partiera en déficit).
* $z_i \in \{0, 1\}$: variable binaria de encendido de bomba en la hora $i$.

### Función objetivo
$$\min_{u, s, \xi, z} \; \sum_{i=0}^{H-1} u_i \;+\; M_{\text{seg}} \sum_{i=0}^{H-1} \xi_i \;+\; \varepsilon_{\text{enc}} \sum_{i=0}^{H-1} z_i$$
con $M_{\text{seg}} = 1000.0$ y $\varepsilon_{\text{enc}} = 0.05$ (penalización simbólica por encendido para evitar fragmentar un riego en múltiples pulsos cuando un solo pulso en la mejor hora es equivalente).

### Restricciones lineales
1. **Balance hídrico proyectado ($H$ igualdades):**
   $$s_0 - \hat{\eta}_0 u_0 = s_{\text{actual}} - \widehat{ET}_{c,0}$$
   $$s_i - s_{i-1} - \hat{\eta}_i u_i = -\widehat{ET}_{c,i}, \quad i = 1, \dots, H-1$$
2. **Protección anti-estrés en cada hora ($H$ desigualdades):**
   $$s_i + \xi_i \ge S_{\text{seg}}, \quad i = 0, \dots, H-1$$
   *(Coherente con la convención de `simular_balance_suelo()` en `main.py`, donde el estrés de la hora $k+1$ se evalúa con la humedad almacenada al cierre de la hora $k$).*
3. **Límites hidráulicos de bomba ($2H$ desigualdades):**
   $$u_i - u_{\max} z_i \le 0, \qquad u_i - u_{\min} z_i \ge 0, \quad i = 0, \dots, H-1$$
4. **Límite de horas de riego por ventana (`1` desigualdad opcional):**
   $$\sum_{i=0}^{H-1} z_i \le \text{max\_horas\_riego\_dia}$$

---

## 4. Replanificación Configurable y Lazo Cerrado (`optimizer.py`)
* Parámetro `paso_replanificacion_h`:
  * **`24` horas (por defecto):** planificación diaria al cierre de la hora `00:00` (cubre las próximas 24 horas).
  * **`6` horas (opción MPC):** replanificación cada 6 horas usando el estado real actualizado $S(t)$ (absorbe lluvias ocurridas o desvíos térmicos dentro del mismo día) y pronósticos más recientes de menor horizonte.
* Desacoplamiento total respecto a la fuente de pronóstico: `simular_lazo_cerrado()` recibe cualquier tabla `pronosticos_df` (`et0_pred_h1..h24`, `wdel_pred_h1..h24`), permitiendo evaluar bajo las mismas reglas exactas:
  1. **IA (Predicciones ML del Paso 2)** — modo `24h` y modo `6h` (MPC).
  2. **Persistencia 24h + MILP** (ablación del valor predictivo del ML).
  3. **Oráculo + MILP** (clima real futuro, cota teórica superior).
  4. **Baseline Tradicional** (`3 mm` a las `13:00` y `18:00` en Oct–Mar).
* Al finalizar la simulación en lazo cerrado, el vector `riego_bruto_mm` generado se verifica pasándolo por `simular_balance_suelo()` de `main.py` con tolerancia `1e-9` para garantizar equivalencia física exacta.
