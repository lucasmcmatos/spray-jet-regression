import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold

from src.data.build_model_tables import load_database, build_diameter_table, build_velocity_table
from src.model.common import N_SPLITS, MAX_TERMS, n_terms, search, search_sweep, pick_simplest
from src.model.compare import CHOSEN, in_range_table, metrics
from src.model.train_mlr import build_mlr, DEGREES, DIAMETER_TARGET, VELOCITY_TARGET
from src.model.train_pcr import build_pcr, pcr_sweep
from src.model.train_pls import build_pls, pls_sweep, MAX_COMPONENTS

INNER_SPLITS = 5    # folds da busca interna (30 simulações de treino / 5 = 6 por fold)


def inner_search(name, X, y, groups, features):
    """Busca interna de grau (e nº de componentes) só nas simulações de treino do fold externo. Entradas fixas."""
    degrees = [d for d in DEGREES if n_terms(len(features), d) <= MAX_TERMS]
    if name == "MLR":
        configs = [{"features": features, "degree": d} for d in degrees]
        results = search(build_mlr, configs, X, y, groups, INNER_SPLITS)
        chosen = pick_simplest(results, ["n_features", "degree"])
    else:
        sweep, cap = (pcr_sweep, None) if name == "PCR" else (pls_sweep, MAX_COMPONENTS)
        configs = [{"features": features, "degree": d, "max_components": min(n_terms(len(features), d), cap or 10 ** 9)} for d in degrees]
        results = search_sweep(sweep, configs, X, y, groups, INNER_SPLITS)
        chosen = pick_simplest(results, ["n_features", "degree", "n_components"])
    return {"degree": int(chosen.degree), **({"n_components": int(chosen.n_components)} if name != "MLR" else {})}


def nested_predict(name, build, features, table, y):
    """Validação aninhada: a escolha do grau e dos componentes é refeita dentro de cada fold de treino externo."""
    pred = np.empty(len(y))
    picked = []
    for train, test in GroupKFold(n_splits=N_SPLITS).split(table, y, table.simulation):     # mesmos folds externos de compare.py
        X_train, y_train = table.iloc[train], y.iloc[train]
        params = inner_search(name, X_train, y_train, X_train.simulation, features)
        model = build(**params).fit(X_train[features], y_train)
        pred[test] = model.predict(table.iloc[test][features]).ravel()
        picked.append(params)
    return pred, picked


if __name__ == "__main__":
    database = load_database()
    tables = {"A": build_diameter_table(database), "B": build_velocity_table(database)}
    plain = in_range_table(tables).set_index(["modelo", "tipo"])        # resultado não aninhado, da comparação final
    pd.set_option("display.width", 200)

    rows, picks = [], []
    for target, models in CHOSEN.items():
        table = tables[target]
        y = table[DIAMETER_TARGET if target == "A" else VELOCITY_TARGET]
        scale = 1000 if target == "A" else 1
        for name, (build, features, _) in models.items():
            pred, picked = nested_predict(name, build, features, table, y)
            m = metrics(y, pred)
            row = {"modelo": target, "tipo": name,
                   "RMSE_aninhado": m["RMSE"] * scale, "RMSE_simples": plain.loc[(target, name), "RMSE"],
                   "MAE_aninhado": m["MAE"] * scale, "R2_aninhado": m["R2"], "R2_simples": plain.loc[(target, name), "R2"]}
            row["otimismo_RMSE_%"] = 100 * (row["RMSE_aninhado"] / row["RMSE_simples"] - 1)
            if target == "B":
                orig = metrics(table.Velocity, 10 ** pred)
                row.update({"RMSE_ms_aninhado": orig["RMSE"], "R2_ms_aninhado": orig["R2"]})
            rows.append(row)
            picks.append(f"{target} {name}: " + " | ".join(
                f"g{p['degree']}" + (f"/{p['n_components']}c" if "n_components" in p else "") for p in picked))
            print(f"{target} {name} ok", flush=True)

    print("\nValidação aninhada (A: RMSE e MAE em mm; B: em log10(m/s)); otimismo = quanto o RMSE sobe ao aninhar")
    print(pd.DataFrame(rows).round(4).to_string(index=False))
    print("\nConfiguração escolhida em cada um dos 6 folds externos (grau/componentes):")
    print("\n".join(picks))
