from itertools import combinations

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold, cross_val_predict
from sklearn.preprocessing import PolynomialFeatures
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

N_SPLITS = 6        # 36 simulações / 6 = 6 simulações em cada fold de teste
MAX_TERMS = 500     # teto de termos do polinômio: candidatos maiores não entram na busca (custo e risco de decorar)


def grouped_predict(model, X, y, groups, n_splits=N_SPLITS):
    """Predições fora da amostra com validação agrupada por simulação. Devolve (predições, folds)."""
    folds = list(GroupKFold(n_splits=n_splits).split(X, y, groups))         # sem embaralhar: o resultado é sempre o mesmo
    return cross_val_predict(model, X, y, cv=folds), folds                  # cada ponto é predito por um modelo que não o viu


def evaluate_grouped(model, X, y, groups, n_splits=N_SPLITS):
    """Validação cruzada agrupada por simulação: nenhuma simulação aparece ao mesmo tempo no treino e no teste."""
    pred, folds = grouped_predict(model, X, y, groups, n_splits)

    fold_r2 = [r2_score(y.iloc[test], pred[test]) for _, test in folds]     # R² de cada fold, para ver a dispersão
    return {
        "RMSE": np.sqrt(mean_squared_error(y, pred)),
        "MAE": mean_absolute_error(y, pred),
        "R2": r2_score(y, pred),
        "R2_fold_std": np.std(fold_r2),
    }


def feature_subsets(features):
    """Todos os subconjuntos não vazios das entradas (2^n - 1). Com poucas entradas, é mais completo que eliminar uma a uma."""
    return [list(c) for r in range(1, len(features) + 1) for c in combinations(features, r)]


def search(build_model, candidates, X, y, groups, n_splits=N_SPLITS):
    """Avalia cada candidato (entradas + hiperparâmetros) com a validação agrupada. Devolve a tabela ordenada por RMSE."""
    rows = []
    for candidate in candidates:
        features = candidate["features"]
        params = {k: v for k, v in candidate.items() if k != "features"}    # o resto vai para o construtor do modelo
        metrics = evaluate_grouped(build_model(**params), X[features], y, groups, n_splits)
        rows.append({"features": "+".join(features), "n_features": len(features), **params, **metrics})
    return pd.DataFrame(rows).sort_values("RMSE").reset_index(drop=True)


def pick_simplest(results, complexity_cols, tol=0.01):
    """Entre os candidatos com RMSE até tol (1%) acima do melhor, escolhe o mais simples (menos entradas, menor grau, ...)."""
    near_best = results[results.RMSE <= results.RMSE.min() * (1 + tol)]
    return near_best.sort_values(complexity_cols + ["RMSE"]).iloc[0]


def search_sweep(sweep_fn, configs, X, y, groups, n_splits=N_SPLITS):
    """Como `search`, mas para modelos em que k componentes são os k primeiros de um ajuste com mais componentes (PCR e PLS).

    Em vez de ajustar um modelo por valor de k, ajusta uma vez por fold com o máximo de componentes e avalia por truncamento.
    sweep_fn(X_train, y_train, X_test, **params) devolve uma matriz (n_test, max_k); a coluna k-1 é a predição com k componentes.
    """
    folds = list(GroupKFold(n_splits=n_splits).split(X, y, groups))             # mesmos folds do evaluate_grouped
    rows = []
    for config in configs:
        features = config["features"]
        params = {k: v for k, v in config.items() if k != "features"}
        Xf = X[features]
        fold_preds = [sweep_fn(Xf.iloc[train], y.iloc[train], Xf.iloc[test], **params) for train, test in folds]
        for k in range(1, fold_preds[0].shape[1] + 1):
            pred = np.empty(len(y))
            for (_, test), fp in zip(folds, fold_preds):
                pred[test] = fp[:, k - 1]                                       # predição com k componentes
            fold_r2 = [r2_score(y.iloc[test], pred[test]) for _, test in folds]
            rows.append({
                "features": "+".join(features), "n_features": len(features), **params, "n_components": k,
                "RMSE": np.sqrt(mean_squared_error(y, pred)), "MAE": mean_absolute_error(y, pred),
                "R2": r2_score(y, pred), "R2_fold_std": np.std(fold_r2),
            })
    return pd.DataFrame(rows).sort_values("RMSE").reset_index(drop=True)


def n_terms(n_features, degree):
    """Quantos termos o polinômio gera (sem o termo constante)."""
    return PolynomialFeatures(degree, include_bias=False).fit(np.zeros((1, n_features))).n_output_features_


def candidate_grid(features, degrees, max_terms=MAX_TERMS):
    """Pares (entradas, grau) da busca: todos os subconjuntos de entradas e graus, limitados pelo nº de termos."""
    return [(f, d) for f in feature_subsets(features) for d in degrees if n_terms(len(f), d) <= max_terms]


def report(results, chosen, title, scale=1.0, unit="", tol=0.01):
    """Imprime os 10 melhores candidatos e o escolhido. `scale` converte RMSE e MAE para a unidade de leitura (ex.: m -> mm)."""
    show = results.drop(columns="max_components", errors="ignore").copy()
    show[["RMSE", "MAE"]] *= scale
    print(f"{title} | validação agrupada | RMSE e MAE em {unit} | 10 melhores de {len(results)}")
    print(show.head(10).round(4).to_string())
    parts = [chosen.features, f"grau {chosen.degree}"]
    if "n_components" in chosen:
        parts.append(f"{chosen.n_components} componentes")
    print(f"\nEscolhido (mais simples até {tol:.0%} do melhor RMSE): {' | '.join(parts)} | "
          f"RMSE {chosen.RMSE * scale:.4f} {unit} | R² {chosen.R2:.4f}")
