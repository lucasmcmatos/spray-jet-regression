import numpy as np
from sklearn.decomposition import PCA
from sklearn.linear_model import LinearRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler

from src.data.build_model_tables import load_database, build_diameter_table, build_velocity_table
from src.model.common import candidate_grid, n_terms, search_sweep, pick_simplest, report, MAX_TERMS
from src.model.train_mlr import DIAMETER_FEATURES, DIAMETER_TARGET, VELOCITY_FEATURES, VELOCITY_TARGET, DEGREES


def build_pcr(degree, n_components):
    return make_pipeline(
        StandardScaler(),                                       # centraliza antes de formar os termos
        PolynomialFeatures(degree, include_bias=False),         # mesmos termos da MLR
        StandardScaler(),                                       # PCA procura variância: sem isso, os termos de grau alto dominam só pela escala
        PCA(n_components=n_components),                         # PCA (via SVD): projeta os termos em componentes ortogonais
        LinearRegression(),                                     # regressão sobre os componentes (por isso PCR)
    )


def pcr_sweep(X_train, y_train, X_test, degree, max_components):
    """Predições com 1, 2, ..., max_components componentes, a partir de um único PCA."""
    prep = make_pipeline(StandardScaler(), PolynomialFeatures(degree, include_bias=False), StandardScaler()).fit(X_train)
    pca = PCA(n_components=max_components).fit(prep.transform(X_train))
    scores_train, scores_test = pca.transform(prep.transform(X_train)), pca.transform(prep.transform(X_test))
    y_mean = y_train.mean()
    beta = scores_train.T @ (y_train.values - y_mean) / (scores_train ** 2).sum(axis=0)   # componentes ortogonais: cada coeficiente é independente
    return y_mean + np.cumsum(scores_test * beta, axis=1)       # soma acumulada = predição com 1, 2, ... componentes


def search_model(table, features, target, title, scale, unit, tol=0.01):
    configs = [{"features": f, "degree": d, "max_components": n_terms(len(f), d)}
               for f, d in candidate_grid(features, DEGREES, MAX_TERMS)]
    results = search_sweep(pcr_sweep, configs, table, table[target], table.simulation)
    chosen = pick_simplest(results, ["n_features", "degree", "n_components"], tol)
    report(results, chosen, title, scale, unit, tol)
    return results, chosen


def search_diameter(tol=0.01):
    table = build_diameter_table(load_database())
    return search_model(table, DIAMETER_FEATURES, DIAMETER_TARGET, "Modelo A (diâmetro) | PCR", 1000, "mm", tol)


def search_velocity(tol=0.01):
    table = build_velocity_table(load_database())
    return search_model(table, VELOCITY_FEATURES, VELOCITY_TARGET, "Modelo B (velocidade) | PCR", 1, "log10(m/s)", tol)


if __name__ == "__main__":
    import sys
    target = sys.argv[1] if len(sys.argv) > 1 else "all"          # diameter, velocity ou all
    if target in ("diameter", "all"):
        search_diameter()
    if target in ("velocity", "all"):
        search_velocity()
