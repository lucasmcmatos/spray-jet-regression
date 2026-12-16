from sklearn.linear_model import LinearRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler

from src.data.build_model_tables import load_database, build_diameter_table, build_velocity_table
from src.model.common import candidate_grid, search, pick_simplest, report, MAX_TERMS

DIAMETER_FEATURES = ["D_in", "X", "X_over_D"]       # entradas candidatas; a busca decide quais ficam
DIAMETER_TARGET = "diameter"
VELOCITY_FEATURES = ["D_in", "X", "Y", "X_over_D", "Y_over_D"]
VELOCITY_TARGET = "log_velocity"
DEGREES = tuple(range(1, 11))


def build_mlr(degree):
    return make_pipeline(
        StandardScaler(),                                       # centraliza antes de formar os termos (evita a colinearidade artificial do VIF)
        PolynomialFeatures(degree, include_bias=False),         # termos de potência e interação (D·X, X², ...)
        LinearRegression(),
    )


def search_model(table, features, target, title, scale, unit, tol=0.01):
    configs = [{"features": f, "degree": d} for f, d in candidate_grid(features, DEGREES, MAX_TERMS)]
    results = search(build_mlr, configs, table, table[target], table.simulation)
    chosen = pick_simplest(results, ["n_features", "degree"], tol)
    report(results, chosen, title, scale, unit, tol)
    return results, chosen


def search_diameter(tol=0.01):
    table = build_diameter_table(load_database())
    return search_model(table, DIAMETER_FEATURES, DIAMETER_TARGET, "Modelo A (diâmetro) | MLR", 1000, "mm", tol)


def search_velocity(tol=0.01):
    table = build_velocity_table(load_database())
    return search_model(table, VELOCITY_FEATURES, VELOCITY_TARGET, "Modelo B (velocidade) | MLR", 1, "log10(m/s)", tol)


if __name__ == "__main__":
    import sys
    target = sys.argv[1] if len(sys.argv) > 1 else "all"          # diameter, velocity ou all
    if target in ("diameter", "all"):
        search_diameter()
    if target in ("velocity", "all"):
        search_velocity()
