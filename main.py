from pathlib import Path
import numpy as np
import pandas as pd

DATASETS_DIR = Path(__file__).resolve().parent / "datasets"
ARCHIVO_CONSOLIDADO = DATASETS_DIR / "datos_consolidados_chumulco_sep2024_nov2026.csv"
ARCHIVO_SALIDA_FINAL = DATASETS_DIR / "dataset_simulado_chumulco_final.csv"
FECHA_CORTE_TEST = "2025-10-01"


# ==============================================================================
# 1. CARGA Y LIMPIEZA DEL DATASET CONSOLIDADO (ESTACIÓN CHUMULCO)
# ==============================================================================
def cargar_agromet(
    ruta_csv: str | Path = ARCHIVO_CONSOLIDADO,
    min_pct_datos: float = 50.0,
    max_gap_default: int = 6,
    max_gap_hr: int = 16,
) -> pd.DataFrame:
    """
    Carga el CSV consolidado (UTF-8), valida la calidad horaria mediante las
    columnas *_pct_datos, asegura continuidad horaria estricta e interpola huecos
    de sensor (hasta 6 h en variables generales y hasta 16 h en humedad relativa
    para cubrir fallos nocturnos de oct-nov 2026 sin romper la serie temporal).
    """
    df = pd.read_csv(ruta_csv, sep=",", decimal=".", encoding="utf-8")

    mapa_columnas = {
        "tiempo_utc_4": "fecha",
        "temperatura_aire_c": "temp_c",
        "humedad_relativa_pct": "hr_pct",
        "precipitacion_acumulada_mm": "precip_mm",
        "radiacion_solar_wm2": "rad_wm2",
        "velocidad_viento_kmh": "viento_kmh",
        "rafaga_viento_kmh": "rafaga_kmh",
        "direccion_viento_grados": "dir_viento",
    }
    df = df.rename(columns=mapa_columnas)

    # Formato exacto validado por regex: DD-MM-YYYY HH:MM (UTC-4 fijo)
    df["fecha"] = pd.to_datetime(df["fecha"], format="%d-%m-%Y %H:%M")
    df = df.sort_values("fecha").drop_duplicates("fecha").set_index("fecha")
    df = df.asfreq("h")

    # Relación entre cada variable meteorológica continua y su columna de calidad
    mapa_calidad = {
        "temp_c": ("temperatura_aire_pct_datos", max_gap_default),
        "hr_pct": ("humedad_relativa_pct_datos", max_gap_hr),
        "rad_wm2": ("radiacion_solar_pct_datos", max_gap_default),
        "viento_kmh": ("velocidad_viento_pct_datos", max_gap_default),
    }

    cols_continuas = list(mapa_calidad.keys())

    # Convertir a numérico, invalidar horas con baja calidad e interpolar huecos
    for col_val, (col_pct, limite_gap) in mapa_calidad.items():
        df[col_val] = pd.to_numeric(df[col_val], errors="coerce")
        if col_pct in df.columns:
            pct = pd.to_numeric(df[col_pct], errors="coerce").fillna(0.0)
            df.loc[pct < min_pct_datos, col_val] = np.nan

        if col_val == "hr_pct":
            # Bandera de trazabilidad: registra qué horas de HR fueron imputadas
            df["hr_imputada"] = df[col_val].isna()

        df[col_val] = df[col_val].interpolate(method="time", limit=limite_gap)

    # Variables opcionales (se filtran por calidad e interpolan huecos <= 6 h)
    if "rafaga_kmh" in df.columns:
        df["rafaga_kmh"] = pd.to_numeric(df["rafaga_kmh"], errors="coerce")
        if "rafaga_viento_pct_datos" in df.columns:
            pct_raf = pd.to_numeric(df["rafaga_viento_pct_datos"], errors="coerce").fillna(0.0)
            df.loc[pct_raf < min_pct_datos, "rafaga_kmh"] = np.nan
        df["rafaga_kmh"] = df["rafaga_kmh"].interpolate(method="time", limit=max_gap_default).clip(lower=0.0)

    if "dir_viento" in df.columns:
        df["dir_viento"] = pd.to_numeric(df["dir_viento"], errors="coerce")
        if "direccion_viento_pct_datos" in df.columns:
            pct_dir = pd.to_numeric(df["direccion_viento_pct_datos"], errors="coerce").fillna(0.0)
            df.loc[pct_dir < min_pct_datos, "dir_viento"] = np.nan
        # Interpolación circular para evitar saltos artificiales entre 359° y 0°
        rad = np.deg2rad(df["dir_viento"])
        sin_dir = pd.Series(np.sin(rad), index=df.index).interpolate(method="time", limit=max_gap_default)
        cos_dir = pd.Series(np.cos(rad), index=df.index).interpolate(method="time", limit=max_gap_default)
        df["dir_viento"] = np.rad2deg(np.arctan2(sin_dir, cos_dir)) % 360.0

    # Precipitación: acumulado dentro de cada hora (mm/h); no se interpola lluvia
    df["precip_mm"] = pd.to_numeric(df["precip_mm"], errors="coerce").clip(lower=0.0).fillna(0.0)
    if "precipitacion_acumulada_pct_datos" in df.columns:
        pct_precip = pd.to_numeric(df["precipitacion_acumulada_pct_datos"], errors="coerce").fillna(0.0)
        df.loc[pct_precip <= 0.0, "precip_mm"] = 0.0

    # Límites físicos y conversión de unidades
    df["hr_pct"] = df["hr_pct"].clip(0.0, 100.0)
    df["rad_wm2"] = df["rad_wm2"].clip(lower=0.0)
    df["viento_kmh"] = df["viento_kmh"].clip(lower=0.0)

    # Velocidad de viento medida a 2 m según estándar OMM (u2 directa)
    df["viento_ms"] = df["viento_kmh"] / 3.6  # km/h -> m/s
    df["rad_mj"] = df["rad_wm2"] * 0.0036     # W/m² -> MJ/(m²·h)

    # Conservar solo columnas limpias de trabajo (descarta las auxiliares *_pct_datos)
    cols_finales = [
        "temp_c", "hr_pct", "hr_imputada", "precip_mm", "rad_wm2", "rad_mj",
        "viento_kmh", "viento_ms", "rafaga_kmh", "dir_viento",
    ]
    df = df[[c for c in cols_finales if c in df.columns]]

    filas_antes = len(df)
    df = df.dropna(subset=cols_continuas)
    filas_descartadas = filas_antes - len(df)
    horas_hr_imputadas = int(df["hr_imputada"].sum())

    print("--- DIAGNÓSTICO DE CARGA ---")
    print(f"Rango temporal:               {df.index.min()} -> {df.index.max()}")
    print(f"Horas totales esperadas:      {filas_antes}")
    print(f"Horas válidas finales:        {len(df)}")
    print(f"Horas descartadas (NaN):      {filas_descartadas}")
    print(f"Horas HR imputadas (<= {max_gap_hr}h):  {horas_hr_imputadas} ({horas_hr_imputadas / len(df) * 100:.2f}%)")

    return df


# ==============================================================================
# 2. GEOMETRÍA SOLAR (FAO-56) Y FILTRO FÍSICO DE RADIACIÓN NOCTURNA
# ==============================================================================
def calcular_ra_horario(
    index: pd.DatetimeIndex,
    lat_deg: float = -37.78923,    # Chumulco: 37° 47' 21" Sur
    lon_deg: float = -72.27794,    # Chumulco: 72° 16' 41" Oeste
    lz_deg: float = 60.0,          # Meridiano UTC-4 (consistente con tiempo_utc_4)
) -> np.ndarray:
    """
    Calcula la radiación extraterrestre horaria Ra (MJ/(m²·h)) según FAO-56
    (Ecs. 28-33), acotando el intervalo horario al ángulo de puesta del sol [-ws, ws]
    para representar con exactitud las horas de amanecer, atardecer y noche astronómica.
    """
    J = index.dayofyear.values
    hora_media = index.hour.values + 0.5
    phi = np.deg2rad(lat_deg)
    lon_west_deg = abs(lon_deg)

    dr = 1.0 + 0.033 * np.cos(2.0 * np.pi * J / 365.0)
    declinacion = 0.409 * np.sin((2.0 * np.pi * J / 365.0) - 1.39)

    b = 2.0 * np.pi * (J - 81.0) / 364.0
    Sc = 0.1645 * np.sin(2.0 * b) - 0.1255 * np.cos(b) - 0.025 * np.sin(b)

    omega = (np.pi / 12.0) * ((hora_media + 0.06667 * (lz_deg - lon_west_deg) + Sc) - 12.0)
    ws = np.arccos(np.clip(-np.tan(phi) * np.tan(declinacion), -1.0, 1.0))

    omega1 = np.clip(omega - np.pi / 24.0, -ws, ws)
    omega2 = np.clip(omega + np.pi / 24.0, -ws, ws)

    Gsc = 0.0820
    Ra = (12.0 * 60.0 / np.pi) * Gsc * dr * (
        (omega2 - omega1) * np.sin(phi) * np.sin(declinacion)
        + np.cos(phi) * np.cos(declinacion) * (np.sin(omega2) - np.sin(omega1))
    )
    return np.clip(Ra, 0.0, None)


def filtrar_radiacion_nocturna(
    df: pd.DataFrame,
    lat_deg: float = -37.78923,
    lon_deg: float = -72.27794,
    lz_deg: float = 60.0,
) -> pd.DataFrame:
    """
    Corrige a 0.0 W/m² (y 0.0 MJ/(m²·h)) las lecturas positivas de radiación solar
    durante la noche astronómica (Ra == 0), eliminando fallos eléctricos del
    piranómetro detectados en ago/oct 2026 y registrando la bandera rad_corregida.
    """
    out = df.copy()
    Ra = calcular_ra_horario(out.index, lat_deg=lat_deg, lon_deg=lon_deg, lz_deg=lz_deg)

    mask_anomala = (Ra == 0.0) & (out["rad_wm2"] > 0.0)
    anomalas_graves = int(((Ra == 0.0) & (out["rad_wm2"] > 5.0)).sum())
    max_anomala = float(out.loc[mask_anomala, "rad_wm2"].max()) if mask_anomala.any() else 0.0

    out["rad_corregida"] = mask_anomala
    out.loc[mask_anomala, "rad_wm2"] = 0.0
    out.loc[mask_anomala, "rad_mj"] = 0.0

    print("\n--- FILTRO FÍSICO DE RADIACIÓN NOCTURNA (Ra == 0) ---")
    print(f"Horas nocturnas corregidas a 0: {int(mask_anomala.sum())} (de ellas >5 W/m²: {anomalas_graves}, máx original: {max_anomala:.1f} W/m²)")
    return out


# ==============================================================================
# 3. CÁLCULO DE ET0 HORARIA (FAO-56 PENMAN-MONTEITH) Y VPD
# ==============================================================================
def calcular_et0_horario(
    df: pd.DataFrame,
    lat_deg: float = -37.78923,    # Chumulco: 37° 47' 21" Sur
    lon_deg: float = -72.27794,    # Chumulco: 72° 16' 41" Oeste
    altitud_m: float = 131.5,      # Punto medio del rango 116 - 147 m s.n.m.
    lz_deg: float = 60.0,          # Meridiano UTC-4 (consistente con tiempo_utc_4)
) -> pd.DataFrame:
    """
    Calcula VPD (kPa) y Evapotranspiración de Referencia Horaria ET0 (mm/h)
    según la Ecuación 53 del manual FAO-56 (Allen et al., 1998).
    """
    out = df.copy()
    T = out["temp_c"].values
    HR = out["hr_pct"].values
    Rs = out["rad_mj"].values
    u2 = out["viento_ms"].values  # Estación a 2 m (estándar OMM)

    # --- A. Presión atmosférica, constante psicrométrica y VPD ---
    P_atm = 101.3 * ((293.0 - 0.0065 * altitud_m) / 293.0) ** 5.26
    gamma = 0.000665 * P_atm

    es = 0.6108 * np.exp((17.27 * T) / (T + 237.3))
    ea = es * (HR / 100.0)
    vpd = np.clip(es - ea, 0.0, None)
    delta = (4098.0 * es) / ((T + 237.3) ** 2)

    # --- B. Geometría solar para Radiación de Cielo Despejado (Rso) ---
    Ra = calcular_ra_horario(out.index, lat_deg=lat_deg, lon_deg=lon_deg, lz_deg=lz_deg)
    Rso = (0.75 + 2e-5 * altitud_m) * Ra

    # --- C. Radiación Neta (Rn) y Flujo de Calor del Suelo (G) ---
    Rns = (1.0 - 0.23) * Rs
    ratio_rad = np.where(Rso > 0.05, np.clip(Rs / np.maximum(Rso, 1e-6), 0.3, 1.0), 0.6)

    sigma_hr = 2.043e-10
    Rnl = (
        sigma_hr
        * ((T + 273.16) ** 4)
        * (0.34 - 0.14 * np.sqrt(np.clip(ea, 0.0, None)))
        * (1.35 * ratio_rad - 0.35)
    )
    Rn = Rns - Rnl
    G = np.where(Rn > 0.0, 0.1 * Rn, 0.5 * Rn)

    # --- D. Ecuación FAO-56 Penman-Monteith Horaria ---
    num = 0.408 * delta * (Rn - G) + gamma * (37.0 / (T + 273.0)) * u2 * vpd
    den = delta + gamma * (1.0 + 0.34 * u2)
    et0 = np.clip(num / den, 0.0, None)

    out["vpd_kpa"] = vpd
    out["et0_mm_h"] = et0
    return out


# ==============================================================================
# 3. PÉRDIDA POR EVAPORACIÓN Y ARRASTRE DE VIENTO (WDEL)
# ==============================================================================
def calcular_wdel(df: pd.DataFrame) -> pd.DataFrame:
    """
    Calcula el porcentaje de agua perdida al regar por aspersión en cada hora
    según Playán et al. (2005): WDEL(%) = 20.3 + 0.214 * U² - 0.00229 * HR².
    """
    out = df.copy()
    u = out["viento_ms"].values
    hr = out["hr_pct"].values

    wdel_pct = 20.3 + 0.214 * (u ** 2) - 0.00229 * (hr ** 2)
    out["wdel_pct"] = np.clip(wdel_pct, 1.0, 60.0)
    out["eficiencia_riego"] = 1.0 - (out["wdel_pct"] / 100.0)
    return out


# ==============================================================================
# 4. ASIGNACIÓN DE SPLIT TEMPORAL (TRAIN / TEST)
# ==============================================================================
def asignar_split(
    df: pd.DataFrame,
    fecha_corte_test: str = FECHA_CORTE_TEST,
) -> pd.DataFrame:
    """
    Etiqueta cada fila en 'train' (2024-09-01 a 2025-09-30) o 'test'
    (2025-10-01 a 2026-11-30) para evitar data leakage en etapas posteriores.
    """
    out = df.copy()
    corte = pd.Timestamp(fecha_corte_test)
    out["split"] = np.where(out.index < corte, "train", "test")
    return out


# ==============================================================================
# 5. SIMULADOR DE BALANCE HÍDRICO HORARIO DEL SUELO
# ==============================================================================
def simular_balance_suelo(
    df: pd.DataFrame,
    riego_bruto_mm: np.ndarray,
    # Origen de kc_cultivo = 0.85 (Manual FAO-56, Allen et al., 1998, Tabla 12):
    # - Equivale al Kc medio estacional de cultivos regados típicos del Biobío/Mulchén:
    #   frutales caducifolios sin cubierta vegetal en etapa media (manzano, cerezo, peral: 0.85-0.95)
    #   o el promedio ponderado de temporada de riego para maíz grano (Kc_ini=0.30, Kc_med=1.20, Kc_fin=0.50)
    #   y arándanos (Kc_ini=0.30, Kc_med=1.05, Kc_fin=0.50).
    kc_cultivo: float = 0.85,
    s_max: float = 180.0,               # Capacidad de Campo (suelo franco, raíz 60 cm)
    s_min: float = 90.0,                # Punto de Marchitez Permanente
    fraccion_agotamiento: float = 0.5,  # Fracción p (FAO-56 Tabla 22) antes de estrés hídrico
    s_inicial: float = 160.0,
) -> pd.DataFrame:
    """
    Simula hora a hora la humedad del suelo (mm), pérdidas WDEL,
    percolación profunda (DP) y horas de estrés hídrico del cultivo.
    """
    n = len(df)
    precip = df["precip_mm"].values
    et_c = df["et0_mm_h"].values * kc_cultivo
    efic = df["eficiencia_riego"].values

    s_umbral = s_max - fraccion_agotamiento * (s_max - s_min)

    suelo = np.zeros(n)
    riego_ef = np.zeros(n)
    perdida_wdel = np.zeros(n)
    percolacion_dp = np.zeros(n)
    et_real = np.zeros(n)
    estres = np.zeros(n, dtype=bool)

    s_actual = s_inicial

    for t in range(n):
        i_bruta = riego_bruto_mm[t]
        i_ef = i_bruta * efic[t]
        riego_ef[t] = i_ef
        perdida_wdel[t] = i_bruta - i_ef

        if s_actual < s_umbral:
            ks = np.clip((s_actual - s_min) / (s_umbral - s_min), 0.0, 1.0)
            estres[t] = True
        else:
            ks = 1.0

        et_a = et_c[t] * ks
        et_real[t] = et_a

        s_tentativo = s_actual + precip[t] + i_ef - et_a

        if s_tentativo > s_max:
            dp = s_tentativo - s_max
            s_actual = s_max
        else:
            dp = 0.0
            s_actual = max(s_tentativo, s_min)

        percolacion_dp[t] = dp
        suelo[t] = s_actual

    res = df.copy()
    res["etc_mm_h"] = et_c
    res["eta_mm_h"] = et_real
    res["riego_bruto_mm"] = riego_bruto_mm
    res["riego_ef_mm"] = riego_ef
    res["perdida_wdel_mm"] = perdida_wdel
    res["percolacion_mm"] = percolacion_dp
    res["suelo_mm"] = suelo
    res["en_estres"] = estres
    return res


# ==============================================================================
# 6. BATERÍA DE 5 PRUEBAS DE CALIDAD (SANITY CHECKS)
# ==============================================================================
def ejecutar_pruebas_calidad(df: pd.DataFrame) -> dict:
    """
    Ejecuta las 5 validaciones de sanidad exigidas por el contexto del proyecto:
      1. Continuidad horaria estricta (0 saltos != 1 hora y 0 NaNs clave).
      2. Radiación solar nocturna (~0 W/m² entre 23:00 y 04:00).
      3. ET0 diaria promedio: enero (verano) claramente mayor que julio (invierno).
      4. Perfil horario de WDEL: mayor pérdida en tarde que en madrugada.
      5. Comparativa de temporada de verano (dic-feb) entre train y test.
    """
    resultados = {}
    print("\n================ PRUEBAS DE CALIDAD (5 CHECKS) ================")

    # 1. Continuidad horaria
    diffs = df.index.to_series().diff().dropna()
    saltos = int((diffs != pd.Timedelta(hours=1)).sum())
    cols_clave = ["temp_c", "hr_pct", "precip_mm", "rad_wm2", "viento_ms", "et0_mm_h", "wdel_pct"]
    nans_clave = int(df[cols_clave].isna().sum().sum())
    ok_1 = (saltos == 0) and (nans_clave == 0)
    resultados["continuidad_horaria"] = ok_1
    print(f"[1] Continuidad horaria: {'OK' if ok_1 else 'FALLO'} | saltos!=1h={saltos}, NaNs_clave={nans_clave}")

    # 2. Radiación nocturna (23:00 a 04:00)
    noche = df[df.index.hour.isin([23, 0, 1, 2, 3, 4])]["rad_wm2"]
    rad_noche_mean = float(noche.mean())
    rad_noche_max = float(noche.max())
    ok_2 = (rad_noche_mean < 1.0) and (rad_noche_max < 25.0)
    resultados["radiacion_nocturna"] = ok_2
    print(
        f"[2] Radiación nocturna (23-04h): {'OK' if ok_2 else 'REVISAR'} | "
        f"media={rad_noche_mean:.3f} W/m², max={rad_noche_max:.2f} W/m²"
    )

    # 3. ET0 diaria enero vs julio
    et0_diaria = df["et0_mm_h"].resample("D").sum()
    et0_ene = float(et0_diaria[et0_diaria.index.month == 1].mean())
    et0_jul = float(et0_diaria[et0_diaria.index.month == 7].mean())
    ok_3 = (3.5 <= et0_ene <= 8.5) and (0.3 <= et0_jul <= 2.5) and (et0_ene > 3.0 * et0_jul)
    resultados["et0_enero_vs_julio"] = ok_3
    print(
        f"[3] ET0 diaria Ene vs Jul: {'OK' if ok_3 else 'REVISAR'} | "
        f"Enero={et0_ene:.2f} mm/día, Julio={et0_jul:.2f} mm/día (ratio={et0_ene / max(et0_jul, 1e-6):.2f}x)"
    )

    # 4. Perfil horario de WDEL
    perfil_wdel = df.groupby(df.index.hour)["wdel_pct"].mean()
    hora_max = int(perfil_wdel.idxmax())
    hora_min = int(perfil_wdel.idxmin())
    wdel_max = float(perfil_wdel.max())
    wdel_min = float(perfil_wdel.min())
    wdel_13 = float(perfil_wdel.loc[13])
    wdel_18 = float(perfil_wdel.loc[18])
    ok_4 = (12 <= hora_max <= 19) and (wdel_max > wdel_min + 5.0)
    resultados["perfil_horario_wdel"] = ok_4
    print(
        f"[4] Perfil horario WDEL: {'OK' if ok_4 else 'REVISAR'} | "
        f"min={wdel_min:.1f}% ({hora_min:02d}:00), max={wdel_max:.1f}% ({hora_max:02d}:00) | "
        f"13:00={wdel_13:.1f}%, 18:00={wdel_18:.1f}%"
    )

    # 5. Comparativa verano Train vs Test (Dic-Feb)
    verano = df[df.index.month.isin([12, 1, 2])]
    resumen_verano = {}
    for sp in ["train", "test"]:
        sub = verano[verano["split"] == sp]
        et0_d = sub["et0_mm_h"].resample("D").sum()
        et0_d = et0_d[et0_d.index.month.isin([12, 1, 2])]
        resumen_verano[sp] = {
            "horas": len(sub),
            "temp_c": float(sub["temp_c"].mean()),
            "hr_pct": float(sub["hr_pct"].mean()),
            "et0_dia": float(et0_d.mean()),
            "wdel_pct": float(sub["wdel_pct"].mean()),
            "precip_mm": float(sub["precip_mm"].sum()),
        }
    ok_5 = (resumen_verano["train"]["horas"] > 2000) and (resumen_verano["test"]["horas"] > 2000)
    resultados["comparativa_verano_train_test"] = ok_5
    print(f"[5] Verano (Dic-Feb) Train vs Test: {'OK' if ok_5 else 'REVISAR'}")
    for sp in ["train", "test"]:
        r = resumen_verano[sp]
        print(
            f"    - {sp:5s} ({r['horas']}h): T={r['temp_c']:.1f}°C, HR={r['hr_pct']:.1f}%, "
            f"ET0={r['et0_dia']:.2f} mm/d, WDEL={r['wdel_pct']:.1f}%, Lluvia={r['precip_mm']:.1f} mm"
        )

    print("===============================================================")
    return resultados


def imprimir_resumen_baseline(sim_trad: pd.DataFrame, sim_sin_riego: pd.DataFrame, etiqueta: str) -> None:
    agua_bombeada = sim_trad["riego_bruto_mm"].sum()
    agua_perdida_aire = sim_trad["perdida_wdel_mm"].sum()
    perc_total = sim_trad["percolacion_mm"].sum()
    perc_natural = sim_sin_riego["percolacion_mm"].sum()
    perc_extra_riego = perc_total - perc_natural
    horas_estres = int(sim_trad["en_estres"].sum())
    horas_estres_sin_riego = int(sim_sin_riego["en_estres"].sum())
    pct_aire = (agua_perdida_aire / agua_bombeada * 100.0) if agua_bombeada > 0 else 0.0

    print(f"\n--- RESULTADOS BASELINE CHUMULCO (13:00 y 18:00 hrs) [{etiqueta}] ---")
    print(f"Agua total bombeada:              {agua_bombeada:.1f} mm")
    print(f"Pérdida por aire/viento (WDEL):   {agua_perdida_aire:.1f} mm ({pct_aire:.1f}%)")
    print(f"Percolación total:                {perc_total:.1f} mm")
    print(f"  - Percolación natural (lluvia): {perc_natural:.1f} mm")
    print(f"  - Percolación extra por riego:  {perc_extra_riego:.1f} mm")
    print(f"Horas de estrés hídrico (riego):  {horas_estres} hrs (sin riego: {horas_estres_sin_riego} hrs)")


# ==============================================================================
# EJECUCIÓN Y VALIDACIÓN DE DATOS (CHUMULCO SEP 2024 - NOV 2026)
# ==============================================================================
if __name__ == "__main__":
    df = cargar_agromet(ARCHIVO_CONSOLIDADO, min_pct_datos=50.0, max_gap_default=6, max_gap_hr=16)

    # Chequeo rápido de sanidad de la lluvia (en Chumulco/Mulchén suele rondar 900 - 1400 mm/año completo)
    lluvia_por_anio = df["precip_mm"].resample("YE").sum()
    print("\n--- CHEQUEO DE PRECIPITACIÓN ANUAL (mm) ---")
    for fecha, total in lluvia_por_anio.items():
        horas_anio = int((df.index.year == fecha.year).sum())
        print(f"Año {fecha.year} ({horas_anio}h): {total:.1f} mm")

    # Filtrar radiación nocturna anómala (Ra == 0), calcular ET0 (FAO-56), WDEL y split
    df = filtrar_radiacion_nocturna(
        df,
        lat_deg=-37.78923,
        lon_deg=-72.27794,
        lz_deg=60.0,
    )
    df = calcular_et0_horario(
        df,
        lat_deg=-37.78923,
        lon_deg=-72.27794,
        altitud_m=131.5,
        lz_deg=60.0,
    )
    df = calcular_wdel(df)
    df = asignar_split(df, fecha_corte_test=FECHA_CORTE_TEST)

    print("\n--- DISTRIBUCIÓN DE SPLITS ---")
    for sp, grp in df.groupby("split", sort=False):
        print(f"{sp:5s}: {len(grp):5d} hrs | {grp.index.min()} -> {grp.index.max()}")

    # Batería de 5 pruebas de calidad
    ejecutar_pruebas_calidad(df)

    # Baseline agricultor tradicional: 3 mm a las 13:00 y 3 mm a las 18:00 en temporada seca (Oct-Mar)
    es_temporada_riego = df.index.month.isin([10, 11, 12, 1, 2, 3])
    es_hora_tradicional = df.index.hour.isin([13, 18])
    riego_tradicional = np.where(es_temporada_riego & es_hora_tradicional, 3.0, 0.0)
    sin_riego = np.zeros(len(df), dtype=float)

    sim_tradicional = simular_balance_suelo(df, riego_bruto_mm=riego_tradicional, kc_cultivo=0.85)
    sim_sin_riego = simular_balance_suelo(df, riego_bruto_mm=sin_riego, kc_cultivo=0.85)

    # Aislar percolación natural vs extra por riego en el dataset de salida
    sim_tradicional["percolacion_sin_riego_mm"] = sim_sin_riego["percolacion_mm"]
    sim_tradicional["percolacion_extra_riego_mm"] = (
        sim_tradicional["percolacion_mm"] - sim_sin_riego["percolacion_mm"]
    )

    imprimir_resumen_baseline(sim_tradicional, sim_sin_riego, "TOTAL 27 MESES")
    for sp in ["train", "test"]:
        mask_sp = sim_tradicional["split"] == sp
        imprimir_resumen_baseline(sim_tradicional[mask_sp], sim_sin_riego[mask_sp], f"SPLIT = {sp.upper()}")

    ARCHIVO_SALIDA_FINAL.parent.mkdir(parents=True, exist_ok=True)
    sim_tradicional.to_csv(ARCHIVO_SALIDA_FINAL, encoding="utf-8")
    print(f"\nDataset simulado final guardado en: {ARCHIVO_SALIDA_FINAL}")
