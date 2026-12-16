import numpy as np
from sklearn.cross_decomposition import PLSRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler

from src.data.build_model_tables import load_database, build_diameter_table
from src.model.common import feature_subsets, search_sweep, pick_simplest
from src.model.train_mlr import DIAMETER_FEATURES, DIAMETER_TARGET, DEGREES
from src.model.train_pcr import n_terms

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


def search_diameter(tol=0.01):
    table = build_diameter_table(load_database())
    configs = [{"features": f, "degree": d, "max_components": min(n_terms(len(f), d), MAX_COMPONENTS)}
               for f in feature_subsets(DIAMETER_FEATURES) for d in DEGREES]
    results = search_sweep(pls_sweep, configs, table, table[DIAMETER_TARGET], table.simulation)
    chosen = pick_simplest(results, ["n_features", "degree", "n_components"], tol)

    show = results.drop(columns="max_components")
    show[["RMSE", "MAE"]] *= 1000
    print("Modelo A (diâmetro) | PLS | validação agrupada | RMSE e MAE em mm | 10 melhores de", len(results))
    print(show.head(10).round(4).to_string())
    print(f"\nEscolhido (mais simples até {tol:.0%} do melhor RMSE): {chosen.features} | grau {chosen.degree} | "
          f"{chosen.n_components} componentes | RMSE {chosen.RMSE * 1000:.3f} mm | R² {chosen.R2:.4f}")
    return results, chosen


if __name__ == "__main__":
    search_diameter()
