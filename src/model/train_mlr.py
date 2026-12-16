import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler

from src.data.build_model_tables import load_database, build_diameter_table
from src.model.common import evaluate_grouped

DIAMETER_FEATURES = ["D_in", "X", "X_over_D"]
DIAMETER_TARGET = "diameter"


def build_mlr(degree):
    return make_pipeline(
        StandardScaler(),                                       # centraliza antes de formar os termos (evita a colinearidade artificial do VIF)
        PolynomialFeatures(degree, include_bias=False),         # termos de potência e interação (D·X, X², ...)
        LinearRegression(),
    )


def run_diameter():
    table = build_diameter_table(load_database())
    X, y, groups = table[DIAMETER_FEATURES], table[DIAMETER_TARGET], table.simulation

    results = {"baseline: só X": evaluate_grouped(make_pipeline(StandardScaler(), LinearRegression()), table[["X"]], y, groups)}
    for degree in (1, 2, 3):
        results[f"MLR grau {degree}"] = evaluate_grouped(build_mlr(degree), X, y, groups)

    summary = pd.DataFrame(results).T
    summary[["RMSE", "MAE"]] *= 1000                            # diâmetro em mm para leitura
    print("Modelo A (diâmetro) | validação agrupada por simulação | RMSE e MAE em mm")
    print(summary.round(4))
    return summary


if __name__ == "__main__":
    run_diameter()
