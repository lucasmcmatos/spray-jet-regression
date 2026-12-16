from itertools import combinations

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold, cross_val_predict
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

N_SPLITS = 6    # 36 simulações / 6 = 6 simulações em cada fold de teste


def evaluate_grouped(model, X, y, groups, n_splits=N_SPLITS):
    """Validação cruzada agrupada por simulação: nenhuma simulação aparece ao mesmo tempo no treino e no teste."""
    folds = list(GroupKFold(n_splits=n_splits).split(X, y, groups))         # sem embaralhar: o resultado é sempre o mesmo
    pred = cross_val_predict(model, X, y, cv=folds)                         # cada ponto é predito por um modelo que não o viu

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


def search(build_model, candidates, X, y, groups):
    """Avalia cada candidato (entradas + hiperparâmetros) com a validação agrupada. Devolve a tabela ordenada por RMSE."""
    rows = []
    for candidate in candidates:
        features = candidate["features"]
        params = {k: v for k, v in candidate.items() if k != "features"}    # o resto vai para o construtor do modelo
        metrics = evaluate_grouped(build_model(**params), X[features], y, groups)
        rows.append({"features": "+".join(features), "n_features": len(features), **params, **metrics})
    return pd.DataFrame(rows).sort_values("RMSE").reset_index(drop=True)


def pick_simplest(results, complexity_cols, tol=0.01):
    """Entre os candidatos com RMSE até tol (1%) acima do melhor, escolhe o mais simples (menos entradas, menor grau, ...)."""
    near_best = results[results.RMSE <= results.RMSE.min() * (1 + tol)]
    return near_best.sort_values(complexity_cols + ["RMSE"]).iloc[0]
