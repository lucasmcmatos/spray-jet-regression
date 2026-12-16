import numpy as np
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
