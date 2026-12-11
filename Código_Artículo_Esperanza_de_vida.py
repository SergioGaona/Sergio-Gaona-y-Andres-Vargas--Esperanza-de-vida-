# ============================================================
# PROYECCIÓN DE ESPERANZA DE VIDA POR REGIÓN MEDIANTE ÁRBOLES
# Base: base_demografia_pib.csv
# Objetivo: LEx
# Horizonte: 2024-2033 (10 años)
# ============================================================

from pathlib import Path
import argparse
import warnings

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

warnings.filterwarnings("ignore", category=FutureWarning)

# ------------------------------------------------------------
# 1. CONFIGURACIÓN
# ------------------------------------------------------------

FEATURES = [
    "Location", "ISO3_code", "LocTypeName", "Time", "LExMale",
    "LExFemale", "IMR", "TFR", "MedianAgePop", "CNMR",
    "TPopulation1July", "PopDensity", "MAC",
    "pib_real_millones_int2021"
]
TARGET = "LEx"

REGIONS = [
    "Africa",
    "Asia",
    "Europe",
    "Latin America and the Caribbean",
    "Northern America",
    "Oceania"
]

# ParentID corresponde a subregiones de la clasificación WPP/ONU.
# Se utiliza únicamente para asignar la región, NO como predictor.
PARENT_TO_REGION = {
    # Africa
    910: "Africa", 911: "Africa", 912: "Africa",
    913: "Africa", 914: "Africa",
    # Asia
    906: "Asia", 920: "Asia", 922: "Asia",
    5500: "Asia", 5501: "Asia",
    # Europe
    923: "Europe", 924: "Europe", 925: "Europe", 926: "Europe",
    # Latin America and the Caribbean
    915: "Latin America and the Caribbean",
    916: "Latin America and the Caribbean",
    931: "Latin America and the Caribbean",
    # Northern America
    918: "Northern America",
    # Oceania
    927: "Oceania", 928: "Oceania"
}

CATEGORICAL = ["Location", "ISO3_code", "LocTypeName"]
NUMERIC = [c for c in FEATURES if c not in CATEGORICAL]

# Ventanas temporales: validación y prueba cronológicas.
TRAIN_END_VALIDATION = 2003
VALIDATION_START = 2004
VALIDATION_END = 2013
TRAIN_END_TEST = 2013
TEST_START = 2014
TEST_END = 2023
HISTORICAL_END = 2023
FORECAST_START = 2024
FORECAST_END = 2033

# ------------------------------------------------------------
# 2. FUNCIONES
# ------------------------------------------------------------

def build_model(max_depth, min_samples_leaf):
    """Preprocesamiento categórico y árbol de decisión."""
    preprocessing = ColumnTransformer(
        transformers=[
            ("categorical",
             OneHotEncoder(handle_unknown="ignore"),
             CATEGORICAL),
            ("numeric", "passthrough", NUMERIC)
        ]
    )

    return Pipeline(steps=[
        ("preprocessing", preprocessing),
        ("tree", DecisionTreeRegressor(
            max_depth=max_depth,
            min_samples_leaf=min_samples_leaf,
            random_state=42
        ))
    ])


def weighted_average_by_year(data, value_column):
    """
    Calcula el promedio regional ponderado por TPopulation1July.
    Se calcula solo con los países presentes en la base acoplada.
    """
    rows = []
    for year, group in data.groupby("Time"):
        valid = group[
            group[value_column].notna()
            & group["TPopulation1July"].notna()
            & (group["TPopulation1July"] > 0)
        ]
        if len(valid) == 0:
            continue

        value = np.average(
            valid[value_column],
            weights=valid["TPopulation1July"]
        )
        rows.append({"Time": int(year), value_column: value})

    return pd.DataFrame(rows).sort_values("Time")


def select_hyperparameters(train, validation):
    """
    Selecciona la complejidad del árbol con el menor MAE
    en la ventana de validación 2004-2013.
    """
    candidates = [
        (depth, leaf)
        for depth in [3, 5, 8, 12, None]
        for leaf in [5, 10, 20]
    ]

    best_config = None
    best_score = np.inf

    for depth, leaf in candidates:
        model = build_model(depth, leaf)
        model.fit(train[FEATURES], train[TARGET])
        predictions = model.predict(validation[FEATURES])
        mae = mean_absolute_error(validation[TARGET], predictions)

        if mae < best_score:
            best_score = mae
            best_config = (depth, leaf)

    return best_config, best_score


# ------------------------------------------------------------
# 3. LECTURA Y VALIDACIÓN DE LA BASE
# ------------------------------------------------------------

def main(input_file):
    input_file = Path(input_file)
    output_dir = input_file.resolve().parent / "resultados_arboles_esperanza_vida"
    output_dir.mkdir(parents=True, exist_ok=True)

    if not input_file.exists():
        raise FileNotFoundError(
            f"No se encontró {input_file}. Coloca el CSV junto al script "
            "o indica su ruta con --input."
        )

    data = pd.read_csv(input_file, low_memory=False)

    required_columns = FEATURES + [TARGET, "ParentID"]
    missing_columns = [c for c in required_columns if c not in data.columns]
    if missing_columns:
        raise ValueError(
            "Faltan columnas necesarias en la base: "
            + ", ".join(missing_columns)
        )

    data["Region"] = data["ParentID"].map(PARENT_TO_REGION)

    # Se conservan solo las seis regiones solicitadas.
    data = data[data["Region"].isin(REGIONS)].copy()

    # Asegurar formato numérico de las variables cuantitativas.
    for col in NUMERIC + [TARGET, "ParentID"]:
        data[col] = pd.to_numeric(data[col], errors="coerce")

    # Eliminar filas sin información necesaria para el modelo.
    data = data.dropna(subset=FEATURES + [TARGET]).copy()
    data["Time"] = data["Time"].astype(int)

    # Comprobar que existe la ventana completa solicitada.
    if data["Time"].min() > 1950 or data["Time"].max() < FORECAST_END:
        raise ValueError(
            "La base debe cubrir al menos 1950-2033 para ejecutar "
            "la evaluación y las estimaciones solicitadas."
        )

    print("\nRESUMEN DE LA BASE")
    print("------------------")
    print(f"Observaciones: {len(data):,}")
    print(f"Países/territorios: {data['Location'].nunique()}")
    print(f"Período: {data['Time'].min()}-{data['Time'].max()}")
    print("\nPaíses por región:")
    print(data.groupby("Region")["Location"].nunique().reindex(REGIONS))

    # --------------------------------------------------------
    # 4. ENTRENAMIENTO, VALIDACIÓN Y PRUEBA POR REGIÓN
    # --------------------------------------------------------

    metrics = []
    country_predictions = []
    regional_series = {}

    for region in REGIONS:
        regional_data = data[data["Region"] == region].copy()
        regional_data = regional_data.sort_values(
            ["Time", "ISO3_code"]
        )

        train_validation = regional_data[
            regional_data["Time"] <= TRAIN_END_VALIDATION
        ]
        validation = regional_data[
            regional_data["Time"].between(
                VALIDATION_START, VALIDATION_END
            )
        ]
        train_test = regional_data[
            regional_data["Time"] <= TRAIN_END_TEST
        ]
        test = regional_data[
            regional_data["Time"].between(TEST_START, TEST_END)
        ]
        historical = regional_data[
            regional_data["Time"] <= HISTORICAL_END
        ]
        future = regional_data[
            regional_data["Time"].between(
                FORECAST_START, FORECAST_END
            )
        ].copy()

        if min(len(train_validation), len(validation),
               len(train_test), len(test), len(future)) == 0:
            raise ValueError(
                f"No hay observaciones suficientes para {region} "
                "en alguna ventana temporal."
            )

        # Selección de hiperparámetros usando únicamente validación.
        (best_depth, best_leaf), validation_mae = (
            select_hyperparameters(train_validation, validation)
        )

        # Evaluación temporal independiente: entrenamiento hasta 2013,
        # evaluación entre 2014 y 2023.
        test_model = build_model(best_depth, best_leaf)
        test_model.fit(train_test[FEATURES], train_test[TARGET])
        test_predictions = test_model.predict(test[FEATURES])

        mae = mean_absolute_error(test[TARGET], test_predictions)
        rmse = np.sqrt(mean_squared_error(
            test[TARGET], test_predictions
        ))
        r2 = r2_score(test[TARGET], test_predictions)

        metrics.append({
            "Region": region,
            "Paises": regional_data["Location"].nunique(),
            "Observaciones_entrenamiento": len(train_test),
            "Observaciones_prueba": len(test),
            "Profundidad_arbol": (
                "Sin límite" if best_depth is None else best_depth
            ),
            "Minimo_observaciones_hoja": best_leaf,
            "MAE_validacion": validation_mae,
            "MAE_prueba": mae,
            "RMSE_prueba": rmse,
            "R2_prueba": r2
        })

        # Modelo final: reentrenamiento con toda la historia 1950-2023.
        final_model = build_model(best_depth, best_leaf)
        final_model.fit(historical[FEATURES], historical[TARGET])

        # Las variables explicativas de 2024-2033 se toman de la base.
        future["LEx_pred"] = final_model.predict(future[FEATURES])

        country_predictions.append(
            future[[
                "Region", "Location", "ISO3_code", "Time",
                "TPopulation1July", "LEx_pred"
            ]]
        )

        # Agregados regionales ponderados por población.
        observed_region = weighted_average_by_year(
            historical, TARGET
        ).rename(columns={TARGET: "LEx_observada"})

        predicted_region = weighted_average_by_year(
            future, "LEx_pred"
        ).rename(columns={"LEx_pred": "LEx_estimada"})

        regional_series[region] = (
            observed_region, predicted_region
        )

        # ----------------------------------------------------
        # 5. GRÁFICO INDIVIDUAL DE CADA REGIÓN
        # ----------------------------------------------------
        fig, ax = plt.subplots(figsize=(10, 5.5))

        ax.plot(
            observed_region["Time"],
            observed_region["LEx_observada"],
            linewidth=2,
            label="Histórico observado (1950-2023)"
        )
        ax.plot(
            predicted_region["Time"],
            predicted_region["LEx_estimada"],
            marker="o",
            linestyle="--",
            linewidth=2,
            label="Estimación del árbol (2024-2033)"
        )
        ax.axvline(2023, color="gray", linestyle=":", linewidth=1)

        ax.set_title(
            f"Esperanza de vida al nacer: {region}",
            fontsize=12
        )
        ax.set_xlabel("Año")
        ax.set_ylabel("Esperanza de vida (años)")
        ax.grid(alpha=0.25)
        ax.legend()
        fig.tight_layout()

        file_region = (
            region.lower()
            .replace(" ", "_")
            .replace(",", "")
            .replace("&", "and")
        )
        fig.savefig(
            output_dir / f"{file_region}.png",
            dpi=200,
            bbox_inches="tight"
        )
        plt.close(fig)

    # --------------------------------------------------------
    # 6. EXPORTAR TABLAS DE RESULTADOS
    # --------------------------------------------------------

    metrics_df = pd.DataFrame(metrics)
    metrics_df.to_csv(
        output_dir / "metricas_validacion.csv",
        index=False,
        encoding="utf-8-sig"
    )

    country_predictions_df = pd.concat(
        country_predictions, ignore_index=True
    )
    country_predictions_df.to_csv(
        output_dir / "predicciones_por_pais_2024_2033.csv",
        index=False,
        encoding="utf-8-sig"
    )

    regional_forecasts = []
    for region in REGIONS:
        _, predicted = regional_series[region]
        predicted = predicted.copy()
        predicted.insert(0, "Region", region)
        regional_forecasts.append(predicted)

    regional_forecasts_df = pd.concat(
        regional_forecasts, ignore_index=True
    )
    regional_forecasts_df.to_csv(
        output_dir / "estimaciones_regionales_2024_2033.csv",
        index=False,
        encoding="utf-8-sig"
    )

    # Tabla compacta para el artículo.
    selected_years = [2024, 2028, 2033]
    compact_rows = []

    for region in REGIONS:
        observed, predicted = regional_series[region]
        obs_2023 = observed.loc[
            observed["Time"] == 2023, "LEx_observada"
        ]
        row = {
            "Region": region,
            "Paises": data[data["Region"] == region]["Location"].nunique(),
            "Historico_2023": (
                float(obs_2023.iloc[0]) if len(obs_2023) else np.nan
            )
        }
        for year in selected_years:
            value = predicted.loc[
                predicted["Time"] == year, "LEx_estimada"
            ]
            row[str(year)] = (
                float(value.iloc[0]) if len(value) else np.nan
            )
        compact_rows.append(row)

    compact_df = pd.DataFrame(compact_rows)
    compact_df.to_csv(
        output_dir / "tabla_resumen_articulo.csv",
        index=False,
        encoding="utf-8-sig"
    )

    # Gráfico conjunto de las seis regiones.
    fig, axes = plt.subplots(3, 2, figsize=(14, 13), sharex=True)
    axes = axes.flatten()

    for ax, region in zip(axes, REGIONS):
        observed, predicted = regional_series[region]
        ax.plot(
            observed["Time"], observed["LEx_observada"],
            linewidth=1.8, label="Histórico 1950-2023"
        )
        ax.plot(
            predicted["Time"], predicted["LEx_estimada"],
            marker="o", linestyle="--", linewidth=1.8,
            label="Estimación 2024-2033"
        )
        ax.axvline(2023, color="gray", linestyle=":", linewidth=1)
        ax.set_title(region)
        ax.set_ylabel("Años")
        ax.grid(alpha=0.25)
        ax.legend(fontsize=8)

    for ax in axes[-2:]:
        ax.set_xlabel("Año")

    fig.suptitle(
        "Evolución y estimación de la esperanza de vida por región",
        fontsize=14
    )
    fig.tight_layout()
    fig.savefig(
        output_dir / "comparacion_seis_regiones.png",
        dpi=200,
        bbox_inches="tight"
    )
    plt.close(fig)

    print("\nMÉTRICAS DE EVALUACIÓN (PRUEBA 2014-2023)")
    print(metrics_df.round(4).to_string(index=False))

    print("\nESTIMACIONES REGIONALES (AÑOS SELECCIONADOS)")
    print(compact_df.round(2).to_string(index=False))

    print(f"\nArchivos generados en: {output_dir.resolve()}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description=(
            "Árboles de decisión para estimar esperanza de vida "
            "por región entre 2024 y 2033."
        )
    )
    parser.add_argument(
        "--input",
        default="base_demografia_pib.csv",
        help="Ruta del CSV unido de demografía y PIB."
    )
    args = parser.parse_args()
    main(args.input)
