from sklearn.linear_model import LinearRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler

from src.data.build_model_tables import load_database, build_diameter_table
from src.model.common import feature_subsets, search, pick_simplest

DIAMETER_FEATURES = ["D_in", "X", "X_over_D"]       # entradas candidatas; a busca decide quais ficam
DIAMETER_TARGET = "diameter"
DEGREES = tuple(range(1, 11))


def build_mlr(degree):
    return make_pipeline(
        StandardScaler(),                                       # centraliza antes de formar os termos (evita a colinearidade artificial do VIF)
        PolynomialFeatures(degree, include_bias=False),         # termos de potência e interação (D·X, X², ...)
        LinearRegression(),
    )


def search_diameter(tol=0.01):
    table = build_diameter_table(load_database())
    candidates = [{"features": f, "degree": d} for f in feature_subsets(DIAMETER_FEATURES) for d in DEGREES]
    results = search(build_mlr, candidates, table, table[DIAMETER_TARGET], table.simulation)
    chosen = pick_simplest(results, ["n_features", "degree"], tol)

    show = results.copy()
    show[["RMSE", "MAE"]] *= 1000                               # diâmetro em mm para leitura
    print("Modelo A (diâmetro) | MLR | validação agrupada | RMSE e MAE em mm | 10 melhores de", len(results))
    print(show.head(10).round(4).to_string())
    print(f"\nEscolhido (mais simples até {tol:.0%} do melhor RMSE): {chosen.features} | grau {chosen.degree} | RMSE {chosen.RMSE * 1000:.3f} mm | R² {chosen.R2:.4f}")
    return results, chosen


if __name__ == "__main__":
    search_diameter()
