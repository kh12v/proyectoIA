from dataclasses import dataclass
import time

import numpy as np
import pandas as pd
from scipy.optimize import Bounds, LinearConstraint, milp

from main import ARCHIVO_SALIDA_FINAL, simular_balance_suelo


# ==============================================================================
# 1. CONFIGURACIÓN DEL OPTIMIZADOR MILP (CALIBRADA EXCLUSIVAMENTE EN TRAIN)
# ==============================================================================
@dataclass
class ConfigOptimizador:
    kc_cultivo: float = 0.85
    s_max: float = 180.0                # Capacidad de Campo (mm)
    s_min: float = 90.0                 # Punto de Marchitez Permanente (mm)
    fraccion_agotamiento: float = 0.5   # p = 0.5 -> s_umbral = 135.0 mm
    margen_seguridad_mm: float = 4.0    # Calibrado en train (cubre p99=2.51, máx=3.33 y 3σ CV=3.41 mm)
    s_techo_mm: float = 165.0           # 15 mm de reserva libre bajo s_max para capturar lluvia
    u_min_mm: float = 1.0               # Lámina mínima por evento de riego (evita micro-riegos)
    u_max_mm: float = 5.0               # Tasa máxima horaria realista de aspersión (mm/h)
    max_horas_riego_dia: int | None = 4 # Máximo de horas activas en una ventana de 24h
    penalizacion_seguridad: float = 1000.0
    costo_encendido: float = 0.05       # Penalización simbólica por arranque para evitar fragmentación
    paso_replanificacion_h: int = 24    # 24h (planificación diaria por defecto) o 6h (MPC)

    @property
    def s_umbral(self) -> float:
        return self.s_max - self.fraccion_agotamiento * (self.s_max - self.s_min)

    @property
    def s_seguridad(self) -> float:
        return self.s_umbral + self.margen_seguridad_mm


# ==============================================================================
# 2. SOLVER MILP PARA UNA VENTANA DE HORIZONTE H (POR DEFECTO 24 HORAS)
# ==============================================================================
def _resolver_milp_interno(
    s_actual: float,
    etc: np.ndarray,
    efic: np.ndarray,
    config: ConfigOptimizador,
    max_horas_override: int | None,
) -> tuple[bool, np.ndarray, np.ndarray, np.ndarray, str]:
    H = len(etc)
    n_vars = 4 * H  # [u (0..H-1), s (H..2H-1), xi (2H..3H-1), z (3H..4H-1)]

    idx_u = np.arange(0, H)
    idx_s = np.arange(H, 2 * H)
    idx_xi = np.arange(2 * H, 3 * H)
    idx_z = np.arange(3 * H, 4 * H)

    # Función objetivo: min sum(u_i) + M * sum(xi_i) + eps * sum(z_i)
    c = np.zeros(n_vars, dtype=float)
    c[idx_u] = 1.0
    c[idx_xi] = config.penalizacion_seguridad
    c[idx_z] = config.costo_encendido

    integrality = np.zeros(n_vars, dtype=int)
    integrality[idx_z] = 1  # Variables binarias de encendido de bomba

    # Cota superior efectiva del suelo (garantiza factibilidad si s_actual > s_techo por lluvia)
    s_upper_eff = max(config.s_techo_mm, float(s_actual))

    lb = np.zeros(n_vars, dtype=float)
    ub = np.empty(n_vars, dtype=float)
    ub[idx_u] = config.u_max_mm
    ub[idx_s] = s_upper_eff
    ub[idx_xi] = np.inf
    ub[idx_z] = 1.0

    # Número de filas de restricciones:
    # H (balance) + H (seguridad) + H (u <= u_max*z) + H (u >= u_min*z) + [1 opcional max_horas]
    usa_cap_horas = (max_horas_override is not None) and (max_horas_override < H)
    n_rows = 4 * H + (1 if usa_cap_horas else 0)

    A = np.zeros((n_rows, n_vars), dtype=float)
    lb_c = np.empty(n_rows, dtype=float)
    ub_c = np.empty(n_rows, dtype=float)

    # 1. Balance hídrico: s_i - s_{i-1} - efic_i * u_i = -etc_i  (con s_{-1} = s_actual)
    for i in range(H):
        A[i, idx_s[i]] = 1.0
        A[i, idx_u[i]] = -efic[i]
        if i == 0:
            rhs = s_actual - etc[i]
        else:
            A[i, idx_s[i - 1]] = -1.0
            rhs = -etc[i]
        lb_c[i] = rhs
        ub_c[i] = rhs

    # 2. Seguridad anti-estrés: s_i + xi_i >= s_seguridad
    s_seg = config.s_seguridad
    for i in range(H):
        row = H + i
        A[row, idx_s[i]] = 1.0
        A[row, idx_xi[i]] = 1.0
        lb_c[row] = s_seg
        ub_c[row] = np.inf

    # 3. Cota superior bomba: u_i - u_max * z_i <= 0
    for i in range(H):
        row = 2 * H + i
        A[row, idx_u[i]] = 1.0
        A[row, idx_z[i]] = -config.u_max_mm
        lb_c[row] = -np.inf
        ub_c[row] = 0.0

    # 4. Lámina mínima bomba: u_i - u_min * z_i >= 0
    for i in range(H):
        row = 3 * H + i
        A[row, idx_u[i]] = 1.0
        A[row, idx_z[i]] = -config.u_min_mm
        lb_c[row] = 0.0
        ub_c[row] = np.inf

    # 5. Máximo de horas de riego en la ventana (opcional)
    if usa_cap_horas:
        row = 4 * H
        A[row, idx_z] = 1.0
        lb_c[row] = -np.inf
        ub_c[row] = float(max_horas_override)

    res = milp(
        c=c,
        integrality=integrality,
        bounds=Bounds(lb, ub),
        constraints=LinearConstraint(A, lb_c, ub_c),
    )

    if not res.success or res.x is None:
        return False, np.zeros(H), np.zeros(H), np.zeros(H), str(res.message)

    x = res.x
    z = np.rint(x[idx_z]).astype(int)
    u = np.where(z == 1, np.clip(x[idx_u], 0.0, config.u_max_mm), 0.0)
    u = np.where(u < 1e-6, 0.0, u)
    s_proj = x[idx_s]
    return True, u, z, s_proj, "optimo_milp"


def planificar_riego_milp(
    s_actual: float,
    et0_pred: np.ndarray,
    wdel_pred: np.ndarray,
    config: ConfigOptimizador | None = None,
) -> dict:
    """
    Calcula la programación horaria óptima de riego bruto u[0..H-1] (mm/h)
    resolviendo el problema MILP sobre las próximas H horas.
    """
    if config is None:
        config = ConfigOptimizador()

    et0_arr = np.clip(np.asarray(et0_pred, dtype=float), 0.0, None)
    wdel_arr = np.clip(np.asarray(wdel_pred, dtype=float), 1.0, 60.0)
    if len(et0_arr) != len(wdel_arr) or len(et0_arr) == 0:
        raise ValueError("et0_pred y wdel_pred deben tener la misma longitud positiva.")

    H = len(et0_arr)
    etc = et0_arr * config.kc_cultivo
    efic = 1.0 - (wdel_arr / 100.0)

    # Atajo exacto: si sin regar el suelo se mantiene >= s_seguridad en toda la ventana, u = 0 es óptimo
    s_libre = s_actual - np.cumsum(etc)
    if float(np.min(s_libre)) >= config.s_seguridad:
        return {
            "riego_bruto_mm": np.zeros(H, dtype=float),
            "encendido_z": np.zeros(H, dtype=int),
            "suelo_proyectado_mm": np.clip(s_libre, config.s_min, config.s_max),
            "usado_solver": False,
            "status": "optimo_sin_riego",
        }

    ok, u, z, s_proj, status = _resolver_milp_interno(
        s_actual=s_actual,
        etc=etc,
        efic=efic,
        config=config,
        max_horas_override=config.max_horas_riego_dia,
    )

    # Respaldo defensivo: si el tope de horas impidiera factibilidad en un caso extremo, relajarlo
    if not ok and config.max_horas_riego_dia is not None:
        ok, u, z, s_proj, status = _resolver_milp_interno(
            s_actual=s_actual,
            etc=etc,
            efic=efic,
            config=config,
            max_horas_override=None,
        )

    if not ok:
        raise RuntimeError(f"El solver MILP no encontró solución factible: {status}")

    return {
        "riego_bruto_mm": u,
        "encendido_z": z,
        "suelo_proyectado_mm": s_proj,
        "usado_solver": True,
        "status": status,
    }


# ==============================================================================
# 3. CONSTRUCCIÓN DE PRONÓSTICOS DE REFERENCIA (ORÁCULO / PERSISTENCIA 24H)
# ==============================================================================
def construir_pronosticos_referencia(
    df_completo: pd.DataFrame,
    tipo: str,
    horizonte: int = 24,
) -> pd.DataFrame:
    """
    Construye un DataFrame con el mismo esquema que datasets/predicciones_ml_test.csv
    (índice 'fecha_origen' y columnas et0_pred_h1..h24, wdel_pred_h1..h24):
      - tipo='oraculo': clima futuro real observado (cota teórica superior).
      - tipo='persistencia_24h': valor del mismo horario 24h atrás (y(t+h-24)).
    """
    if tipo not in ("oraculo", "persistencia_24h"):
        raise ValueError(f"Tipo de pronóstico no soportado: {tipo}")

    cols = {}
    for h in range(1, horizonte + 1):
        shift = -h if tipo == "oraculo" else (24 - h)
        cols[f"et0_pred_h{h}"] = df_completo["et0_mm_h"].shift(shift).values
        cols[f"wdel_pred_h{h}"] = df_completo["wdel_pct"].shift(shift).values

    out = pd.DataFrame(cols, index=df_completo.index)
    out.index.name = "fecha_origen"
    return out.dropna()


# ==============================================================================
# 4. SIMULACIÓN EN LAZO CERRADO (PLANTA FÍSICA REAL + OPTIMIZADOR MILP)
# ==============================================================================
def simular_lazo_cerrado(
    df_real: pd.DataFrame,
    pronosticos_df: pd.DataFrame,
    config: ConfigOptimizador | None = None,
    s_inicial: float = 160.0,
) -> tuple[pd.DataFrame, dict]:
    """
    Ejecuta el ciclo cerrado sobre el clima real observado en df_real:
      1. Cada 'paso_replanificacion_h' horas (24h por defecto o 6h MPC), consulta la
         humedad real actual S(t) y el pronóstico de 24h disponible en 'pronosticos_df'.
      2. Resuelve el MILP y programa las próximas 'paso_replanificacion_h' horas.
      3. Aplica esas decisiones sobre la planta física real (precipitación, ET0 y WDEL reales).
      4. Valida equivalencia exacta contra simular_balance_suelo() de main.py.
    """
    if config is None:
        config = ConfigOptimizador()

    paso = int(config.paso_replanificacion_h)
    if not (1 <= paso <= 24):
        raise ValueError(f"paso_replanificacion_h debe estar entre 1 y 24, recibido: {paso}")

    n = len(df_real)
    fechas = df_real.index
    precip = df_real["precip_mm"].values
    et_c_real = df_real["et0_mm_h"].values * config.kc_cultivo
    efic_real = df_real["eficiencia_riego"].values

    cols_et0 = [f"et0_pred_h{h}" for h in range(1, 25)]
    cols_wdel = [f"wdel_pred_h{h}" for h in range(1, 25)]

    # Mapeo rápido fecha_origen -> fila numérica en pronosticos_df
    pron_et0 = pronosticos_df[cols_et0].to_numpy(dtype=float)
    pron_wdel = pronosticos_df[cols_wdel].to_numpy(dtype=float)
    mapa_origen = {ts: idx for idx, ts in enumerate(pronosticos_df.index)}

    s_umbral = config.s_umbral
    s_actual = float(s_inicial)

    riego_bruto = np.zeros(n, dtype=float)
    suelo_lazo = np.zeros(n, dtype=float)

    n_ciclos = 0
    n_solver = 0
    n_atajo_cero = 0
    tiempos_solver_ms: list[float] = []

    for k in range(n):
        # --- A. Paso físico real de la hora k (idéntico a simular_balance_suelo) ---
        i_bruta = riego_bruto[k]
        i_ef = i_bruta * efic_real[k]

        if s_actual < s_umbral:
            ks = float(np.clip((s_actual - config.s_min) / (s_umbral - config.s_min), 0.0, 1.0))
        else:
            ks = 1.0

        et_a = et_c_real[k] * ks
        s_tentativo = s_actual + precip[k] + i_ef - et_a

        if s_tentativo > config.s_max:
            s_actual = config.s_max
        else:
            s_actual = max(s_tentativo, config.s_min)

        suelo_lazo[k] = s_actual

        # --- B. Replanificación al cierre de la hora k para las horas k+1 .. k+paso ---
        horas_restantes = n - 1 - k
        if horas_restantes <= 0:
            continue

        if k % paso == 0:
            fecha_k = fechas[k]
            et0_win = None
            wdel_win = None

            if fecha_k in mapa_origen:
                idx_p = mapa_origen[fecha_k]
                et0_win = pron_et0[idx_p]
                wdel_win = pron_wdel[idx_p]
            else:
                # Borde final (ej. últimas 23h de test): usar el origen más reciente desplazado
                for retro in range(1, 24):
                    if k - retro >= 0 and fechas[k - retro] in mapa_origen:
                        idx_p = mapa_origen[fechas[k - retro]]
                        et0_win = pron_et0[idx_p, retro:]
                        wdel_win = pron_wdel[idx_p, retro:]
                        break

            if et0_win is not None and len(et0_win) > 0:
                t0 = time.perf_counter()
                sol = planificar_riego_milp(s_actual, et0_win, wdel_win, config=config)
                dt_ms = (time.perf_counter() - t0) * 1000.0

                n_ciclos += 1
                if sol["usado_solver"]:
                    n_solver += 1
                    tiempos_solver_ms.append(dt_ms)
                else:
                    n_atajo_cero += 1

                n_aplicar = min(paso, horas_restantes, len(sol["riego_bruto_mm"]))
                riego_bruto[k + 1 : k + 1 + n_aplicar] = sol["riego_bruto_mm"][:n_aplicar]

    # Verificación exacta contra el simulador oficial de main.py
    sim_oficial = simular_balance_suelo(
        df_real,
        riego_bruto_mm=riego_bruto,
        kc_cultivo=config.kc_cultivo,
        s_max=config.s_max,
        s_min=config.s_min,
        fraccion_agotamiento=config.fraccion_agotamiento,
        s_inicial=s_inicial,
    )
    assert np.allclose(sim_oficial["suelo_mm"].values, suelo_lazo, atol=1e-9), (
        "Discrepancia detectada entre el lazo cerrado y simular_balance_suelo()."
    )

    eventos_pos = riego_bruto[riego_bruto > 0.0]
    stats = {
        "paso_replanificacion_h": paso,
        "ciclos_planificacion": n_ciclos,
        "llamadas_solver_milp": n_solver,
        "atajos_sin_riego": n_atajo_cero,
        "tiempo_medio_solver_ms": float(np.mean(tiempos_solver_ms)) if tiempos_solver_ms else 0.0,
        "horas_con_riego": int(len(eventos_pos)),
        "lamina_min_evento_mm": float(np.min(eventos_pos)) if len(eventos_pos) > 0 else 0.0,
        "lamina_max_evento_mm": float(np.max(eventos_pos)) if len(eventos_pos) > 0 else 0.0,
        "micro_riegos_bajo_umin": int(np.sum(eventos_pos < config.u_min_mm - 1e-5)),
    }
    return sim_oficial, stats


# ==============================================================================
# 5. PRUEBAS UNITARIAS FÍSICAS Y VALIDACIÓN EN TRAIN (SIN TOCAR TEST)
# ==============================================================================
def ejecutar_pruebas_unitarias() -> None:
    cfg = ConfigOptimizador()
    et0_dia = np.array(
        [0.0, 0.0, 0.0, 0.0, 0.0, 0.02, 0.08, 0.20, 0.35, 0.50, 0.62, 0.70,
         0.72, 0.68, 0.60, 0.48, 0.34, 0.18, 0.06, 0.02, 0.0, 0.0, 0.0, 0.0]
    )  # Suma ~5.55 mm -> ETc ~4.72 mm/día
    wdel_dia = np.array(
        [6.0, 5.5, 5.0, 4.0, 3.0, 3.2, 4.5, 7.0, 10.0, 13.0, 16.0, 18.0,
         19.0, 20.0, 20.5, 19.5, 18.0, 16.0, 13.0, 10.0, 8.0, 7.0, 6.5, 6.0]
    )  # Mínimo en índice 4 (3.0%) y 5 (3.2%)

    # Caso 1: Suelo húmedo (173 mm) -> 0 riego (atajo exacto)
    s1 = planificar_riego_milp(173.0, et0_dia, wdel_dia, cfg)
    assert np.all(s1["riego_bruto_mm"] == 0.0) and not s1["usado_solver"]

    # Caso 2: Suelo cerca del umbral (140 mm) -> riega en la hora más barata (índice 4, WDEL=3.0%)
    s2 = planificar_riego_milp(140.0, et0_dia, wdel_dia, cfg)
    u2 = s2["riego_bruto_mm"]
    pos2 = u2[u2 > 0]
    assert len(pos2) >= 1
    assert np.all(pos2 >= cfg.u_min_mm - 1e-6) and np.all(pos2 <= cfg.u_max_mm + 1e-6)
    assert u2[4] > 0.0, f"Debió elegir la hora más eficiente (idx 4), obtuvo: {np.where(u2 > 0)[0]}"
    assert np.min(s2["suelo_proyectado_mm"]) >= cfg.s_seguridad - 1e-6

    # Caso 3: Suelo ya en estrés (130 mm) -> factible (no falla) y recupera respetando u_max
    s3 = planificar_riego_milp(130.0, et0_dia, wdel_dia, cfg)
    u3 = s3["riego_bruto_mm"]
    assert np.sum(u3) > 10.0
    assert np.all(u3 <= cfg.u_max_mm + 1e-6)
    assert np.all(u3[u3 > 0] >= cfg.u_min_mm - 1e-6)

    # Caso 4: Suelo saturado tras lluvia fuerte (179.5 mm > s_techo) -> factible y 0 riego
    s4 = planificar_riego_milp(179.5, et0_dia, wdel_dia, cfg)
    assert np.all(s4["riego_bruto_mm"] == 0.0)

    # Caso 5: Demanda pequeña (0.3 mm bajo s_seg) -> respeta u_min = 1.0 mm (cero micro-riegos)
    s5 = planificar_riego_milp(139.0 + 4.4, et0_dia, wdel_dia, cfg)  # déficit ~0.32 mm
    pos5 = s5["riego_bruto_mm"][s5["riego_bruto_mm"] > 0]
    assert len(pos5) == 1 and pos5[0] >= cfg.u_min_mm - 1e-6

    print("Pruebas unitarias MILP (5/5 escenarios físicos): OK")


def _resumen_linea(nombre: str, sim: pd.DataFrame, sim_sin_riego: pd.DataFrame, stats: dict | None = None) -> None:
    bombeada = sim["riego_bruto_mm"].sum()
    wdel_mm = sim["perdida_wdel_mm"].sum()
    pct_wdel = (wdel_mm / bombeada * 100.0) if bombeada > 0 else 0.0
    perc_extra = (sim["percolacion_mm"] - sim_sin_riego["percolacion_mm"]).sum()
    estres = int(sim["en_estres"].sum())
    extra = ""
    if stats is not None:
        extra = (
            f" | hrs_riego={stats['horas_con_riego']:3d}, "
            f"u_min={stats['lamina_min_evento_mm']:.2f}mm, "
            f"micro={stats['micro_riegos_bajo_umin']}, "
            f"solver={stats['tiempo_medio_solver_ms']:.1f}ms"
        )
    print(
        f"  {nombre:26s} | Bombeo={bombeada:6.1f} mm | WDEL={wdel_mm:5.1f} mm ({pct_wdel:4.1f}%) "
        f"| Perc.Extra={perc_extra:5.1f} mm | Estrés={estres:3d} h{extra}"
    )


if __name__ == "__main__":
    ejecutar_pruebas_unitarias()

    # Validación de sanidad del optimizador SOLO en SPLIT = TRAIN (sin tocar TEST)
    df = pd.read_csv(ARCHIVO_SALIDA_FINAL, index_col="fecha", parse_dates=True, encoding="utf-8")
    df_train = df[df["split"] == "train"].copy()

    pron_orac_tr = construir_pronosticos_referencia(df_train, "oraculo")
    pron_pers_tr = construir_pronosticos_referencia(df_train, "persistencia_24h")
    sim_sin_riego_tr = simular_balance_suelo(df_train, np.zeros(len(df_train)), kc_cultivo=0.85, s_inicial=160.0)

    print("\n--- VALIDACIÓN DE SANIDAD DEL OPTIMIZADOR MILP SOLO EN TRAIN (SIN TOCAR TEST) ---")
    _resumen_linea("Baseline Tradicional", df_train, sim_sin_riego_tr)

    for paso in (24, 6):
        cfg = ConfigOptimizador(paso_replanificacion_h=paso)
        sim_p, st_p = simular_lazo_cerrado(df_train, pron_pers_tr, config=cfg, s_inicial=160.0)
        sim_o, st_o = simular_lazo_cerrado(df_train, pron_orac_tr, config=cfg, s_inicial=160.0)
        _resumen_linea(f"MILP Persistencia ({paso}h)", sim_p, sim_sin_riego_tr, st_p)
        _resumen_linea(f"MILP Oráculo ({paso}h)", sim_o, sim_sin_riego_tr, st_o)
