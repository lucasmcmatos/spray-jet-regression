import numpy as np
from sklearn.cross_decomposition import PLSRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler

from src.data.build_model_tables import load_database, build_diameter_table, build_velocity_table
from src.model.common import candidate_grid, n_terms, search_sweep, pick_simplest, report, MAX_TERMS
from src.model.train_mlr import DIAMETER_FEATURES, DIAMETER_TARGET, VELOCITY_FEATURES, VELOCITY_TARGET, DEGREES

MAX_COMPONENTS = 100        # teto de componentes latentes testados (para os polinômios de muitos termos)


def build_pls(degree, n_components):
    return make_pipeline(
        StandardScaler(),                                       # centraliza antes de formar os termos
        PolynomialFeatures(degree, include_bias=False),         # mesmos termos da MLR
        PLSRegression(n_components=n_components, scale=True),   # PLS: componentes escolhidos pela covariância com o alvo (o PCA só olha as entradas)
    )


def pls_sweep(X_train, y_train, X_test, degree, max_components):
    """Predições com 1, 2, ..., max_components componentes latentes, a partir de um único ajuste."""
    prep = make_pipeline(StandardScaler(), PolynomialFeatures(degree, include_bias=False), StandardScaler()).fit(X_train)
    Z_train, Z_test = prep.transform(X_train), prep.transform(X_test)
    y_mean, y_std = y_train.mean(), y_train.std(ddof=0)
    pls = PLSRegression(n_components=max_components, scale=False).fit(Z_train, (y_train.values - y_mean) / y_std)
    preds = []
    for k in range(1, max_components + 1):                      # os k primeiros componentes do PLS são os mesmos de um ajuste com k
        coef = pls.x_rotations_[:, :k] @ pls.y_loadings_[:, :k].T
        preds.append(y_mean + y_std * (Z_test @ coef).ravel())
    return np.column_stack(preds)


def search_model(table, features, target, title, scale, unit, tol=0.01):
    configs = [{"features": f, "degree": d, "max_components": min(n_terms(len(f), d), MAX_COMPONENTS)}
               for f, d in candidate_grid(features, DEGREES, MAX_TERMS)]
    results = search_sweep(pls_sweep, configs, table, table[target], table.simulation)
    chosen = pick_simplest(results, ["n_features", "degree", "n_components"], tol)
    report(results, chosen, title, scale, unit, tol)
    return results, chosen


def search_diameter(tol=0.01):
    table = build_diameter_table(load_database())
    return search_model(table, DIAMETER_FEATURES, DIAMETER_TARGET, "Modelo A (diâmetro) | PLS", 1000, "mm", tol)


def search_velocity(tol=0.01):
    table = build_velocity_table(load_database())
    return search_model(table, VELOCITY_FEATURES, VELOCITY_TARGET, "Modelo B (velocidade) | PLS", 1, "log10(m/s)", tol)


if __name__ == "__main__":
    import sys
    target = sys.argv[1] if len(sys.argv) > 1 else "all"          # diameter, velocity ou all
    if target in ("diameter", "all"):
        search_diameter()
    if target in ("velocity", "all"):
        search_velocity()
