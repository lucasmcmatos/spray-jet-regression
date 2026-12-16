import numpy as np
from sklearn.decomposition import PCA
from sklearn.linear_model import LinearRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler

from src.data.build_model_tables import load_database, build_diameter_table
from src.model.common import feature_subsets, search_sweep, pick_simplest
from src.model.train_mlr import DIAMETER_FEATURES, DIAMETER_TARGET, DEGREES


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


def n_terms(n_features, degree):
    return PolynomialFeatures(degree, include_bias=False).fit(np.zeros((1, n_features))).n_output_features_


def search_diameter(tol=0.01):
    table = build_diameter_table(load_database())
    configs = [{"features": f, "degree": d, "max_components": n_terms(len(f), d)}
               for f in feature_subsets(DIAMETER_FEATURES) for d in DEGREES]
    results = search_sweep(pcr_sweep, configs, table, table[DIAMETER_TARGET], table.simulation)
    chosen = pick_simplest(results, ["n_features", "degree", "n_components"], tol)

    show = results.drop(columns="max_components")
    show[["RMSE", "MAE"]] *= 1000                               # diâmetro em mm
    print("Modelo A (diâmetro) | PCR | validação agrupada | RMSE e MAE em mm | 10 melhores de", len(results))
    print(show.head(10).round(4).to_string())
    print(f"\nEscolhido (mais simples até {tol:.0%} do melhor RMSE): {chosen.features} | grau {chosen.degree} | "
          f"{chosen.n_components} componentes | RMSE {chosen.RMSE * 1000:.3f} mm | R² {chosen.R2:.4f}")
    return results, chosen


if __name__ == "__main__":
    search_diameter()
