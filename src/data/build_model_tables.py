import os
import numpy as np
import pandas as pd

from src.data.create_database import PROCESSED_DATA_DIR

DIAMETER_FRACTION = 0.05    # Limiar do diâmetro: fração da velocidade no eixo (5%; 2% fica como sensibilidade)
Y_MAX = 0.20                # Corte do Modelo B (m): acima disso há efeito de borda do domínio


def load_database():
    return pd.read_csv(os.path.join(PROCESSED_DATA_DIR, "database.csv"))


def jet_radius(r, v, fraction):
    """Raio onde a velocidade cruza fraction * (velocidade no eixo), interpolando em log entre dois pontos da grade."""
    target = fraction * v[0]                                # v[0] é o ponto do eixo (Y = 0)
    below = np.where(v <= target)[0]                        # pontos que já estão abaixo do limiar
    if len(below) == 0 or below[0] == 0:
        return np.nan                                       # nunca cruza dentro da grade
    i = below[0]                                            # primeiro ponto abaixo do limiar
    a = (np.log(target) - np.log(v[i - 1])) / (np.log(v[i]) - np.log(v[i - 1]))     # posição do cruzamento entre i-1 e i (0 a 1)
    return r[i - 1] + a * (r[i] - r[i - 1])


def build_diameter_table(df, fraction=DIAMETER_FRACTION):
    """Tabela do Modelo A: uma linha por Line (36 x 10 = 360). A velocidade só entra para construir o rótulo."""
    rows = []
    for (simulation, x), line in df.groupby(["simulation", "X"]):
        line = line.sort_values("Y")                        # a interpolação precisa do Y em ordem crescente
        radius = jet_radius(line.Y.values, line.Velocity.values, fraction)
        d_in = line.D_in.iloc[0]
        rows.append({"simulation": simulation, "D_in": d_in, "X": x, "X_over_D": x / d_in, "diameter": 2 * radius})
    return pd.DataFrame(rows)


def build_velocity_table(df, y_max=Y_MAX):
    """Tabela do Modelo B: uma linha por ponto com Y <= y_max (33 por Line). O alvo é log10(Velocity)."""
    table = df[df.Y <= y_max + 1e-9].copy()                 # folga de 1e-9 contra erro de ponto flutuante na borda
    table["X_over_D"] = table.X / table.D_in
    table["Y_over_D"] = table.Y / table.D_in
    table["log_velocity"] = np.log10(table.Velocity)
    return table.reset_index(drop=True)


if __name__ == "__main__":
    database = load_database()
    diameter = build_diameter_table(database)
    velocity = build_velocity_table(database)
    print(f"Modelo A: {diameter.shape} | NaN: {int(diameter.isna().sum().sum())}")
    print(f"Modelo B: {velocity.shape} | NaN: {int(velocity.isna().sum().sum())}")
