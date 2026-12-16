import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from src.data.build_model_tables import load_database, build_diameter_table, build_velocity_table
from src.model.common import grouped_predict
from src.model.train_mlr import build_mlr, DIAMETER_TARGET, VELOCITY_TARGET
from src.model.train_pcr import build_pcr
from src.model.train_pls import build_pls

# Configurações escolhidas pelas buscas (train_mlr, train_pcr e train_pls): (construtor, entradas, hiperparâmetros)
CHOSEN = {
    "A": {
        "MLR": (build_mlr, ["D_in", "X"], {"degree": 10}),
        "PCR": (build_pcr, ["D_in", "X"], {"degree": 10, "n_components": 64}),
        "PLS": (build_pls, ["D_in", "X"], {"degree": 10, "n_components": 58}),      # trocado de D_in+X+X_over_D: o X_over_D extrapolava no canto (d2_8, X = 90 mm)
    },
    "B": {
        "MLR": (build_mlr, ["D_in", "X", "Y"], {"degree": 6}),
        "PCR": (build_pcr, ["X", "Y", "X_over_D"], {"degree": 9, "n_components": 126}),
        "PLS": (build_pls, ["X", "Y", "X_over_D"], {"degree": 9, "n_components": 57}),
    },
}
D_HIGH = 0.0080     # extrapolação para cima: treina com D <= 8,0 mm e testa com D > 8,0 mm
D_LOW = 0.0040      # extrapolação para baixo: treina com D >= 4,0 mm e testa com D < 4,0 mm


def metrics(y_true, y_pred):
    return {"RMSE": np.sqrt(mean_squared_error(y_true, y_pred)), "MAE": mean_absolute_error(y_true, y_pred), "R2": r2_score(y_true, y_pred)}


def in_range_table(tables):
    """Validação agrupada (interpolação). O Modelo B também é avaliado na escala original (m/s)."""
    rows = []
    for target, models in CHOSEN.items():
        table = tables[target]
        y = table[DIAMETER_TARGET if target == "A" else VELOCITY_TARGET]
        for name, (build, features, params) in models.items():
            pred, _ = grouped_predict(build(**params), table[features], y, table.simulation)
            m = metrics(y, pred)
            row = {"modelo": target, "tipo": name, "RMSE": m["RMSE"], "MAE": m["MAE"], "R2": m["R2"]}
            if target == "A":
                row.update({"RMSE": m["RMSE"] * 1000, "MAE": m["MAE"] * 1000})              # mm
            else:
                orig = metrics(table.Velocity, 10 ** pred)                                  # volta de log10 para m/s
                row.update({"RMSE_ms": orig["RMSE"], "MAE_ms": orig["MAE"], "R2_ms": orig["R2"]})
            rows.append(row)
    return pd.DataFrame(rows)


def extrapolation_table(tables):
    """Treina em parte da faixa de D e testa na outra, para declarar a faixa de validade."""
    rows = []
    for target, models in CHOSEN.items():
        table = tables[target]
        y = table[DIAMETER_TARGET if target == "A" else VELOCITY_TARGET]
        for name, (build, features, params) in models.items():
            row = {"modelo": target, "tipo": name}
            for label, train in (("D>8mm", table.D_in <= D_HIGH), ("D<4mm", table.D_in >= D_LOW)):
                model = build(**params).fit(table.loc[train, features], y[train])
                pred = model.predict(table.loc[~train, features]).ravel()
                rmse = np.sqrt(mean_squared_error(y[~train], pred))
                row[f"RMSE {label}"] = rmse * 1000 if target == "A" else rmse
            rows.append(row)
    return pd.DataFrame(rows)


def error_by_y_band(table):
    """Modelo B: erro por faixa de Y. As métricas agregadas são dominadas pela cauda lenta (Y >= 25 mm, 85% dos pontos)."""
    bands = {"Y = 0 (eixo)": table.Y == 0, "Y = 6,1 mm": np.isclose(table.Y, 0.00612, atol=1e-4),
             "12 <= Y < 25 mm": (table.Y > 0.012) & (table.Y < 0.025), "Y >= 25 mm": table.Y >= 0.025}
    rows = []
    for name, (build, features, params) in CHOSEN["B"].items():
        pred, _ = grouped_predict(build(**params), table[features], table[VELOCITY_TARGET], table.simulation)
        rel_error = np.abs(10 ** pred - table.Velocity) / table.Velocity
        for band, mask in bands.items():
            rows.append({"tipo": name, "faixa": band, "pontos": int(mask.sum()),
                         "RMSE_log": np.sqrt(np.mean((pred - table[VELOCITY_TARGET])[mask] ** 2)),
                         "erro_rel_mediano_%": 100 * np.median(rel_error[mask]), "erro_rel_p90_%": 100 * np.quantile(rel_error[mask], 0.9)})
    return pd.DataFrame(rows)


if __name__ == "__main__":
    database = load_database()
    tables = {"A": build_diameter_table(database), "B": build_velocity_table(database)}
    pd.set_option("display.width", 160)

    print("Validação agrupada (interpolação) | A: RMSE e MAE em mm | B: RMSE e MAE em log10(m/s), e *_ms em m/s")
    print(in_range_table(tables).round(4).to_string(index=False))
    print("\nExtrapolação (treina fora da faixa testada) | A: RMSE em mm | B: RMSE em log10(m/s)")
    print(extrapolation_table(tables).round(3).to_string(index=False))

    print("\nModelo B por faixa de Y (validação agrupada): erro relativo da velocidade em m/s")
    print(error_by_y_band(tables["B"]).round(3).to_string(index=False))
