from pathlib import Path
import pandas as pd

DATASETS_DIR = Path(__file__).resolve().parent / "datasets"

# Archivos individuales exportados desde Agromet (Chumulco, sep 2024 - nov 2026)
FILES_CONFIG = [
    {
        "file": "agrometeorologia-20261205021235.csv",
        "var_col": "temperatura_aire_c",
        "pct_col": "temperatura_aire_pct_datos",
    },
    {
        "file": "agrometeorologia-20261205033608.csv",
        "var_col": "humedad_relativa_pct",
        "pct_col": "humedad_relativa_pct_datos",
    },
    {
        "file": "agrometeorologia-20261205033657.csv",
        "var_col": "precipitacion_acumulada_mm",
        "pct_col": "precipitacion_acumulada_pct_datos",
    },
    {
        "file": "agrometeorologia-20261205033735.csv",
        "var_col": "radiacion_solar_wm2",
        "pct_col": "radiacion_solar_pct_datos",
    },
    {
        "file": "agrometeorologia-20261205041043.csv",
        "var_col": "velocidad_viento_kmh",
        "pct_col": "velocidad_viento_pct_datos",
    },
    {
        "file": "agrometeorologia-20261205034419.csv",
        "var_col": "rafaga_viento_kmh",
        "pct_col": "rafaga_viento_pct_datos",
    },
    {
        "file": "agrometeorologia-20261205041126.csv",
        "var_col": "direccion_viento_grados",
        "pct_col": "direccion_viento_pct_datos",
    },
]

OUTPUT_FILE = DATASETS_DIR / "datos_consolidados_chumulco_sep2024_nov2026.csv"


def process_csvs():
    data_dict = {}
    base_time = None

    for idx, config in enumerate(FILES_CONFIG):
        filepath = DATASETS_DIR / config["file"]
        print(f"[{idx + 1}/{len(FILES_CONFIG)}] Procesando: {filepath}")

        # Leer CSV saltando las primeras 5 líneas de metadatos
        df = pd.read_csv(filepath, skiprows=5, encoding="utf-8")

        time_col = df.columns[0]
        val_col_orig = df.columns[1]
        pct_col_orig = df.columns[2]

        # Filtrar únicamente filas con timestamp válido (DD-MM-YYYY HH:MM)
        mask = df[time_col].str.match(r"^\d{2}-\d{2}-\d{4}\s+\d{2}:\d{2}$", na=False)
        df_clean = df[mask].reset_index(drop=True)

        current_time = df_clean[time_col]

        if base_time is None:
            base_time = current_time
            data_dict["tiempo_utc_4"] = base_time
        else:
            # Validar que los timestamps coincidan exactamente
            if not (base_time.values == current_time.values).all():
                raise ValueError(f"Discrepancia en la serie temporal para el archivo: {filepath}")

        # Agregar columnas de variable y calidad
        data_dict[config["var_col"]] = df_clean[val_col_orig]
        data_dict[config["pct_col"]] = df_clean[pct_col_orig]

    # Construir DataFrame consolidado manteniendo el orden cronológico estricto
    consolidated_df = pd.DataFrame(data_dict)

    print("\n--- Resumen del Conjunto Consolidado ---")
    print("Dimensiones (filas, columnas):", consolidated_df.shape)
    print("Columnas:", list(consolidated_df.columns))
    print("Primer timestamp:", consolidated_df["tiempo_utc_4"].iloc[0])
    print("Último timestamp:", consolidated_df["tiempo_utc_4"].iloc[-1])

    # Guardar en CSV con codificación UTF-8
    OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)
    consolidated_df.to_csv(OUTPUT_FILE, index=False, encoding="utf-8")
    print(f"\nArchivo guardado exitosamente en: {OUTPUT_FILE}")


if __name__ == "__main__":
    process_csvs()
