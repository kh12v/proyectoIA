"""
Etapa 0: Procesamiento de datos meteorológicos (Estación Chumulco) y física del suelo.
- Consolida los 7 CSV crudos de Agromet (si aún no existe el consolidado).
- Limpia fallos de sensores (humedad relativa y picos nocturnos de radiación).
- Calcula ET0 horaria (FAO-56), pérdida WDEL (Playán 2005) y balance hídrico del suelo.
"""
from pathlib import Path
import numpy as np
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent
DATASETS_DIR = BASE_DIR / "datasets"
ARCHIVO_CONSOLIDADO = DATASETS_DIR / "datos_consolidados_chumulco_sep2024_nov2026.csv"
ARCHIVO_PROCESADO = DATASETS_DIR / "dataset_procesado_chumulco.csv"

# Parámetros físicos de Estación Chumulco (Región del Biobío, Chile)
LAT_DEG = -37.78923
LON_DEG = -72.27794
ALTITUD_M = 131.5
LZ_DEG = 60.0  # Huso horario fijo UTC-4
FECHA_CORTE_TEST = "2025-10-01"

# Parámetros agronómicos del cultivo y suelo
KC_CULTIVO = 0.85
S_MAX = 180.0   # Capacidad de Campo (mm)
S_MIN = 90.0    # Punto de Marchitez Permanente (mm)
S_UMBRAL = 135.0  # Umbral de estrés hídrico (p = 0.5)

ARCHIVOS_CRUDOS = [
    ("agrometeorologia-20261205021235.csv", "temperatura_aire_c", "temperatura_aire_pct_datos"),
    ("agrometeorologia-20261205033608.csv", "humedad_relativa_pct", "humedad_relativa_pct_datos"),
    ("agrometeorologia-20261205033657.csv", "precipitacion_acumulada_mm", "precipitacion_acumulada_pct_datos"),
    ("agrometeorologia-20261205033735.csv", "radiacion_solar_wm2", "radiacion_solar_pct_datos"),
    ("agrometeorologia-20261205041043.csv", "velocidad_viento_kmh", "velocidad_viento_pct_datos"),
    ("agrometeorologia-20261205034419.csv", "rafaga_viento_kmh", "rafaga_viento_pct_datos"),
    ("agrometeorologia-20261205041126.csv", "direccion_viento_grados", "direccion_viento_pct_datos"),
]


def consolidar_csvs_crudos(forzar: bool = False) -> Path:
    """Une los 7 archivos CSV de Agromet en un único CSV horario limpio."""
    if ARCHIVO_CONSOLIDADO.exists() and not forzar:
        return ARCHIVO_CONSOLIDADO

    datos = {}
    tiempo_base = None
    for nombre_archivo, col_var, col_pct in ARCHIVOS_CRUDOS:
        df = pd.read_csv(DATASETS_DIR / nombre_archivo, skiprows=5, encoding="utf-8")
        c_time, c_val, c_pct = df.columns[0], df.columns[1], df.columns[2]
        mask = df[c_time].str.match(r"^\d{2}-\d{2}-\d{4}\s+\d{2}:\d{2}$", na=False)
        df = df[mask].reset_index(drop=True)

        if tiempo_base is None:
            tiempo_base = df[c_time]
            datos["tiempo_utc_4"] = tiempo_base
        elif not (tiempo_base.values == df[c_time].values).all():
            raise ValueError(f"Timestamps desalineados en {nombre_archivo}")

        datos[col_var] = df[c_val]
        datos[col_pct] = df[c_pct]

    DATASETS_DIR.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(datos).to_csv(ARCHIVO_CONSOLIDADO, index=False, encoding="utf-8")
    return ARCHIVO_CONSOLIDADO


def calcular_ra_horario(index: pd.DatetimeIndex) -> np.ndarray:
    """Radiación extraterrestre horaria Ra (MJ/(m²·h)) según FAO-56."""
    J = index.dayofyear.values
    hora_media = index.hour.values + 0.5
    phi = np.deg2rad(LAT_DEG)

    dr = 1.0 + 0.033 * np.cos(2.0 * np.pi * J / 365.0)
    decl = 0.409 * np.sin((2.0 * np.pi * J / 365.0) - 1.39)
    b = 2.0 * np.pi * (J - 81.0) / 364.0
    Sc = 0.1645 * np.sin(2.0 * b) - 0.1255 * np.cos(b) - 0.025 * np.sin(b)

    omega = (np.pi / 12.0) * ((hora_media + 0.06667 * (LZ_DEG - abs(LON_DEG)) + Sc) - 12.0)
    ws = np.arccos(np.clip(-np.tan(phi) * np.tan(decl), -1.0, 1.0))
    omega1 = np.clip(omega - np.pi / 24.0, -ws, ws)
    omega2 = np.clip(omega + np.pi / 24.0, -ws, ws)

    Ra = (12.0 * 60.0 / np.pi) * 0.0820 * dr * (
        (omega2 - omega1) * np.sin(phi) * np.sin(decl)
        + np.cos(phi) * np.cos(decl) * (np.sin(omega2) - np.sin(omega1))
    )
    return np.clip(Ra, 0.0, None)


def preparar_datos(forzar_consolidacion: bool = False) -> pd.DataFrame:
    """
    Carga el CSV consolidado, sanea fallos de sensores, calcula ET0 (FAO-56),
    WDEL (Playán 2005) y etiqueta el split temporal (train / test).
    """
    ruta_csv = consolidar_csvs_crudos(forzar=forzar_consolidacion)
    df = pd.read_csv(ruta_csv, encoding="utf-8")

    df = df.rename(columns={
        "tiempo_utc_4": "fecha",
        "temperatura_aire_c": "temp_c",
        "humedad_relativa_pct": "hr_pct",
        "precipitacion_acumulada_mm": "precip_mm",
        "radiacion_solar_wm2": "rad_wm2",
        "velocidad_viento_kmh": "viento_kmh",
        "rafaga_viento_kmh": "rafaga_kmh",
    })
    df["fecha"] = pd.to_datetime(df["fecha"], format="%d-%m-%Y %H:%M")
    df = df.sort_values("fecha").drop_duplicates("fecha").set_index("fecha").asfreq("h")

    # 1. Limpieza de variables continuas (invalidar pct_datos < 50% e interpolar huecos)
    # Humedad relativa admite huecos hasta 16h para cubrir fallos nocturnos de oct-nov 2026
    limites = {
        "temp_c": ("temperatura_aire_pct_datos", 6),
        "hr_pct": ("humedad_relativa_pct_datos", 16),
        "rad_wm2": ("radiacion_solar_pct_datos", 6),
        "viento_kmh": ("velocidad_viento_pct_datos", 6),
        "rafaga_kmh": ("rafaga_viento_pct_datos", 6),
    }
    for col, (col_pct, max_gap) in limites.items():
        df[col] = pd.to_numeric(df[col], errors="coerce")
        if col_pct in df.columns:
            pct = pd.to_numeric(df[col_pct], errors="coerce").fillna(0.0)
            df.loc[pct < 50.0, col] = np.nan
        df[col] = df[col].interpolate(method="time", limit=max_gap)

    # Precipitación horaria (mm/h): ya viene acumulada por hora, no se interpola
    df["precip_mm"] = pd.to_numeric(df["precip_mm"], errors="coerce").clip(lower=0.0).fillna(0.0)
    if "precipitacion_acumulada_pct_datos" in df.columns:
        pct_p = pd.to_numeric(df["precipitacion_acumulada_pct_datos"], errors="coerce").fillna(0.0)
        df.loc[pct_p <= 0.0, "precip_mm"] = 0.0

    # 2. Límites físicos, filtro de radiación nocturna (Ra == 0) y conversión de unidades
    df["hr_pct"] = df["hr_pct"].clip(0.0, 100.0)
    df["rad_wm2"] = df["rad_wm2"].clip(lower=0.0)
    df["viento_ms"] = df["viento_kmh"].clip(lower=0.0) / 3.6
    df["rafaga_kmh"] = df["rafaga_kmh"].clip(lower=0.0)

    Ra = calcular_ra_horario(df.index)
    df.loc[Ra == 0.0, "rad_wm2"] = 0.0  # Corrige picos nocturnos anómalos del piranómetro
    df["rad_mj"] = df["rad_wm2"] * 0.0036
    df["ra_mj"] = Ra

    # 3. ET0 horaria (FAO-56 Penman-Monteith) y VPD
    T = df["temp_c"].values
    HR = df["hr_pct"].values
    Rs = df["rad_mj"].values
    u2 = df["viento_ms"].values

    P_atm = 101.3 * ((293.0 - 0.0065 * ALTITUD_M) / 293.0) ** 5.26
    gamma = 0.000665 * P_atm
    es = 0.6108 * np.exp((17.27 * T) / (T + 237.3))
    ea = es * (HR / 100.0)
    vpd = np.clip(es - ea, 0.0, None)
    delta = (4098.0 * es) / ((T + 237.3) ** 2)

    Rso = (0.75 + 2e-5 * ALTITUD_M) * Ra
    Rns = (1.0 - 0.23) * Rs
    ratio_rad = np.where(Rso > 0.05, np.clip(Rs / np.maximum(Rso, 1e-6), 0.3, 1.0), 0.6)
    Rnl = 2.043e-10 * ((T + 273.16) ** 4) * (0.34 - 0.14 * np.sqrt(np.clip(ea, 0.0, None))) * (1.35 * ratio_rad - 0.35)
    Rn = Rns - Rnl
    G = np.where(Rn > 0.0, 0.1 * Rn, 0.5 * Rn)

    num = 0.408 * delta * (Rn - G) + gamma * (37.0 / (T + 273.0)) * u2 * vpd
    den = delta + gamma * (1.0 + 0.34 * u2)
    df["vpd_kpa"] = vpd
    df["et0_mm_h"] = np.clip(num / den, 0.0, None)

    # 4. Pérdida por evaporación y arrastre de viento (Playán et al., 2005)
    df["wdel_pct"] = np.clip(20.3 + 0.214 * (u2 ** 2) - 0.00229 * (HR ** 2), 1.0, 60.0)
    df["eficiencia_riego"] = 1.0 - (df["wdel_pct"] / 100.0)

    # 5. Split temporal estricto (train: sep 2024 - sep 2025 | test: oct 2025 - nov 2026)
    df["split"] = np.where(df.index < pd.Timestamp(FECHA_CORTE_TEST), "train", "test")

    cols = [
        "temp_c", "hr_pct", "precip_mm", "rad_wm2", "rad_mj", "ra_mj",
        "viento_ms", "rafaga_kmh", "vpd_kpa", "et0_mm_h", "wdel_pct",
        "eficiencia_riego", "split",
    ]
    df = df[cols].dropna()
    df.to_csv(ARCHIVO_PROCESADO, encoding="utf-8")
    return df


def simular_balance_suelo(
    df: pd.DataFrame,
    riego_bruto_mm: np.ndarray,
    s_inicial: float = 160.0,
) -> pd.DataFrame:
    """Simula hora a hora la humedad del suelo (mm), pérdidas WDEL, percolación y estrés."""
    n = len(df)
    precip = df["precip_mm"].values
    et_c = df["et0_mm_h"].values * KC_CULTIVO
    efic = df["eficiencia_riego"].values

    suelo = np.zeros(n)
    riego_ef = np.zeros(n)
    perdida_wdel = np.zeros(n)
    percolacion = np.zeros(n)
    estres = np.zeros(n, dtype=bool)

    s_actual = float(s_inicial)
    for t in range(n):
        i_bruta = float(riego_bruto_mm[t])
        i_ef = i_bruta * efic[t]
        riego_ef[t] = i_ef
        perdida_wdel[t] = i_bruta - i_ef

        if s_actual < S_UMBRAL:
            ks = float(np.clip((s_actual - S_MIN) / (S_UMBRAL - S_MIN), 0.0, 1.0))
            estres[t] = True
        else:
            ks = 1.0

        s_tentativo = s_actual + precip[t] + i_ef - (et_c[t] * ks)
        if s_tentativo > S_MAX:
            percolacion[t] = s_tentativo - S_MAX
            s_actual = S_MAX
        else:
            percolacion[t] = 0.0
            s_actual = max(s_tentativo, S_MIN)
        suelo[t] = s_actual

    res = df.copy()
    res["riego_bruto_mm"] = riego_bruto_mm
    res["riego_ef_mm"] = riego_ef
    res["perdida_wdel_mm"] = perdida_wdel
    res["percolacion_mm"] = percolacion
    res["suelo_mm"] = suelo
    res["en_estres"] = estres
    return res
