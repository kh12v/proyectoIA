from pathlib import Path
import pandas as pd

DATASETS_DIR = Path(__file__).resolve().parent / "datasets"
ARCHIVO_CONSOLIDADO = DATASETS_DIR / "datos_consolidados_chumulco_sep2024_nov2026.csv"

df = pd.read_csv(ARCHIVO_CONSOLIDADO, encoding="utf-8")
df["fecha"] = pd.to_datetime(df["tiempo_utc_4"], format="%d-%m-%Y %H:%M")
df = df.set_index("fecha").sort_index()

diffs = df.index.to_series().diff().dropna()
print("--- INTEGRIDAD TEMPORAL ---")
print(f"Archivo:       {ARCHIVO_CONSOLIDADO}")
print(f"Filas totales: {len(df)} | {df.index.min()} -> {df.index.max()}")
print(f"Saltos != 1h:  {(diffs != pd.Timedelta(hours=1)).sum()}")

vars_check = [
    ("temperatura_aire_c", "temperatura_aire_pct_datos"),
    ("humedad_relativa_pct", "humedad_relativa_pct_datos"),
    ("precipitacion_acumulada_mm", "precipitacion_acumulada_pct_datos"),
    ("radiacion_solar_wm2", "radiacion_solar_pct_datos"),
    ("velocidad_viento_kmh", "velocidad_viento_pct_datos"),
    ("rafaga_viento_kmh", "rafaga_viento_pct_datos"),
    ("direccion_viento_grados", "direccion_viento_pct_datos"),
]

print("\n--- HORAS INVÁLIDAS POR VARIABLE (NaN o pct_datos menor a 50) ---")
for col_val, col_pct in vars_check:
    val_nan = pd.to_numeric(df[col_val], errors="coerce").isna()
    pct_bajo = pd.to_numeric(df[col_pct], errors="coerce").fillna(0) < 50
    invalida = val_nan | pct_bajo

    # Calcular racha máxima de horas consecutivas inválidas
    if invalida.any():
        grp = (invalida != invalida.shift()).cumsum()
        rachas = invalida[invalida].groupby(grp[invalida]).size()
        max_racha = int(rachas.max())
        rachas_gt6 = int((rachas > 6).sum())
    else:
        max_racha = 0
        rachas_gt6 = 0

    print(
        f"{col_val:28s}: {invalida.sum():5d} hrs | "
        f"NaN={val_nan.sum():3d}, pct<50={pct_bajo.sum():3d} | "
        f"max_racha={max_racha:2d}h, huecos>6h={rachas_gt6}"
    )

print("\n--- HORAS TOTALES CON AL MENOS 1 VARIABLE CONTINUA INVÁLIDA POR MES ---")
vars_continuas = vars_check[:2] + vars_check[3:5]
cualquier_falla = pd.Series(False, index=df.index)
for col_val, col_pct in vars_continuas:
    cualquier_falla |= pd.to_numeric(df[col_val], errors="coerce").isna()
    cualquier_falla |= pd.to_numeric(df[col_pct], errors="coerce").fillna(0) < 50

por_mes = cualquier_falla.resample("ME").sum()
print(por_mes[por_mes > 0])
