"""
Fase 2: Planificador Heurístico Diario de Riego y Generador de Recomendaciones.
Regla clara en 4 pasos:
  1. Proyectar la humedad del suelo sin riego para las próximas 24 horas.
  2. Si se mantiene >= S_SEGURIDAD (139 mm), no regar (0 mm).
  3. Si falta agua, calcular el déficit efectivo necesario.
  4. Asignar el riego en las horas con menor WDEL predicho antes del déficit,
     respetando lámina mínima (1.0 mm), tasa máxima (5.0 mm/h) y techo (165 mm).
"""
import numpy as np
import pandas as pd

from datos import KC_CULTIVO, S_MAX, S_MIN, S_UMBRAL, simular_balance_suelo

S_SEGURIDAD = 139.0  # 4 mm sobre el umbral de estrés (135 mm) para absorber error de pronóstico
S_TECHO = 165.0      # 15 mm bajo Capacidad de Campo (180 mm) para capturar lluvia
U_MIN_MM = 1.0       # Lámina mínima por evento de riego (evita micro-riegos)
U_MAX_MM = 5.0       # Tasa máxima horaria de aspersión (mm/h)


def planificar_dia_heuristico(
    s_actual: float,
    et0_24h: np.ndarray,
    wdel_24h: np.ndarray,
) -> np.ndarray:
    """Decide la lámina de riego bruto (mm/h) para cada una de las próximas H horas."""
    et0 = np.clip(np.asarray(et0_24h, dtype=float), 0.0, None)
    wdel = np.clip(np.asarray(wdel_24h, dtype=float), 1.0, 60.0)
    H = len(et0)

    etc = et0 * KC_CULTIVO
    efic = 1.0 - (wdel / 100.0)

    # Paso 1: Proyectar humedad del suelo sin riego
    s_sin_riego = s_actual - np.cumsum(etc)
    if float(np.min(s_sin_riego)) >= S_SEGURIDAD:
        return np.zeros(H, dtype=float)  # Paso 2: No hace falta regar hoy

    # Paso 3: Calcular déficit efectivo y priorizar horas ANTES de cruzar S_SEGURIDAD
    deficit_ef = S_SEGURIDAD - float(np.min(s_sin_riego))
    primera_baja = int(np.argmax(s_sin_riego < S_SEGURIDAD))

    horas_tempranas = sorted(range(0, primera_baja + 1), key=lambda h: wdel[h])
    horas_restantes = sorted(range(primera_baja + 1, H), key=lambda h: wdel[h])
    orden_horas = horas_tempranas + horas_restantes

    # Paso 4: Asignar agua en las horas con menor WDEL respetando [U_MIN_MM, U_MAX_MM] y S_TECHO
    riego = np.zeros(H, dtype=float)
    for h in orden_horas:
        if deficit_ef <= 1e-6:
            break

        # Espacio disponible en el suelo en la hora h para no exceder S_TECHO
        s_en_h = s_actual + np.sum(riego[: h + 1] * efic[: h + 1]) - np.sum(etc[: h + 1])
        espacio_ef = max(0.0, S_TECHO - s_en_h)
        if espacio_ef < U_MIN_MM * efic[h]:
            continue

        u_necesaria = deficit_ef / efic[h]
        u_max_techo = espacio_ef / efic[h]
        u_aplicar = min(max(u_necesaria, U_MIN_MM), U_MAX_MM, u_max_techo)

        if u_aplicar >= U_MIN_MM - 1e-6:
            riego[h] = u_aplicar
            deficit_ef -= u_aplicar * efic[h]

    return riego


def simular_lazo_cerrado_test(
    df_test: pd.DataFrame,
    preds_test: pd.DataFrame,
    s_inicial: float,
) -> pd.DataFrame:
    """
    Aplica la planificación heurística diaria (cada 24 horas) sobre el clima real de test
    y devuelve la simulación física oficial verificada.
    """
    n = len(df_test)
    fechas = df_test.index
    precip = df_test["precip_mm"].values
    et_c_real = df_test["et0_mm_h"].values * KC_CULTIVO
    efic_real = df_test["eficiencia_riego"].values

    cols_et0 = [f"et0_pred_h{h}" for h in range(1, 25)]
    cols_wdel = [f"wdel_pred_h{h}" for h in range(1, 25)]
    mapa_preds = {ts: i for i, ts in enumerate(preds_test.index)}
    arr_et0 = preds_test[cols_et0].values
    arr_wdel = preds_test[cols_wdel].values

    riego_bruto = np.zeros(n, dtype=float)
    s_actual = float(s_inicial)

    for k in range(n):
        # Actualizar planta real en la hora k
        i_ef = riego_bruto[k] * efic_real[k]
        ks = float(np.clip((s_actual - S_MIN) / (S_UMBRAL - S_MIN), 0.0, 1.0)) if s_actual < S_UMBRAL else 1.0
        s_tent = s_actual + precip[k] + i_ef - (et_c_real[k] * ks)
        s_actual = S_MAX if s_tent > S_MAX else max(s_tent, S_MIN)

        # Planificar una vez al día (cada 24 horas) para las próximas 24h
        restantes = n - 1 - k
        if restantes > 0 and k % 24 == 0:
            et0_win, wdel_win = None, None
            if fechas[k] in mapa_preds:
                idx = mapa_preds[fechas[k]]
                et0_win, wdel_win = arr_et0[idx], arr_wdel[idx]
            else:
                for retro in range(1, 24):
                    if k - retro >= 0 and fechas[k - retro] in mapa_preds:
                        idx = mapa_preds[fechas[k - retro]]
                        et0_win = arr_et0[idx, retro:]
                        wdel_win = arr_wdel[idx, retro:]
                        break

            if et0_win is not None and len(et0_win) > 0:
                plan = planificar_dia_heuristico(s_actual, et0_win, wdel_win)
                n_ap = min(24, restantes, len(plan))
                riego_bruto[k + 1 : k + 1 + n_ap] = plan[:n_ap]

    return simular_balance_suelo(df_test, riego_bruto_mm=riego_bruto, s_inicial=s_inicial)


def generar_recomendacion_riego(
    fecha_base: pd.Timestamp,
    s_actual: float,
    et0_24h: np.ndarray,
    wdel_24h: np.ndarray,
) -> dict:
    """Genera una recomendación operativa clara para las próximas 24 horas."""
    plan = planificar_dia_heuristico(s_actual, et0_24h, wdel_24h)
    demanda_etc = float(np.sum(et0_24h * KC_CULTIVO))
    suelo_sin_riego = float(s_actual - demanda_etc)

    eventos = []
    for i, lamina in enumerate(plan):
        if lamina > 0.0:
            ts = fecha_base + pd.Timedelta(hours=i + 1)
            eventos.append({
                "fecha_hora": ts.strftime("%d-%m-%Y %H:%M"),
                "lamina_mm": round(float(lamina), 2),
                "volumen_m3_ha": round(float(lamina * 10.0), 1),
                "wdel_estimado_pct": round(float(wdel_24h[i]), 1),
            })

    total_mm = float(np.sum(plan))
    wdel_ponderado = (
        float(np.sum(plan * wdel_24h) / total_mm) if total_mm > 0 else 0.0
    )
    # Referencia de pérdida si se regara a las 13:00 del día siguiente
    horas_fut = [(fecha_base + pd.Timedelta(hours=i + 1)).hour for i in range(len(wdel_24h))]
    wdel_13h = float(wdel_24h[horas_fut.index(13)]) if 13 in horas_fut else float(np.max(wdel_24h))

    return {
        "fecha_base": fecha_base.strftime("%d-%m-%Y %H:%M"),
        "humedad_actual_mm": round(float(s_actual), 1),
        "demanda_etc_24h_mm": round(demanda_etc, 2),
        "suelo_proyectado_sin_riego_mm": round(suelo_sin_riego, 1),
        "debe_regar": total_mm > 0.0,
        "total_regar_mm": round(total_mm, 2),
        "total_regar_m3_ha": round(total_mm * 10.0, 1),
        "wdel_estimado_pct": round(wdel_ponderado, 1),
        "wdel_referencia_13h_pct": round(wdel_13h, 1),
        "eventos": eventos,
    }
