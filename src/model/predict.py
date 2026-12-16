"""Predição do diâmetro e da velocidade do jato com os modelos escolhidos (MLR, PCR ou PLS).

Entradas em milímetros: D (diâmetro do orifício), X (distância ao orifício) e, opcionalmente, Y (distância ao eixo).
Saídas: diâmetro e raio do jato em mm (Modelo A) e velocidade em m/s no ponto (X, Y) (Modelo B).

Um ponto:   uv run python -m src.model.predict --D 5.0 --X 40 --Y 10
Em lote:    uv run python -m src.model.predict --input entrada.csv --output saida.csv
"""
import argparse
import sys

import numpy as np
import pandas as pd

from src.data.build_model_tables import load_database, build_diameter_table, build_velocity_table
from src.model.compare import CHOSEN

MODELS = ("MLR", "PCR", "PLS")
DEFAULT_DIAMETER_MODEL = "PLS"      # menor RMSE aninhado no diâmetro (empate técnico entre os três)
DEFAULT_VELOCITY_MODEL = "PCR"      # menor RMSE aninhado na velocidade
CORE_Y_MM = 25.0                    # abaixo disso (região do núcleo e da borda) o Modelo B erra de 20% a 50% (mediana); acima, cerca de 10%
TOLERANCE = 1e-6                    # folga na faixa de validade, contra erro de ponto flutuante (ex.: 9,8 mm = 0,0098 m x 1000)


class SprayJetPredictor:
    """Ajusta os modelos escolhidos com as 36 simulações e prevê para novos pontos."""

    def __init__(self, diameter_model=DEFAULT_DIAMETER_MODEL, velocity_model=DEFAULT_VELOCITY_MODEL):
        for name in (diameter_model, velocity_model):
            if name not in MODELS:
                raise ValueError(f"Modelo desconhecido: {name}. Use um de {MODELS}.")
        database = load_database()
        table_a, table_b = build_diameter_table(database), build_velocity_table(database)

        build, self.features_a, params = CHOSEN["A"][diameter_model]
        self.model_a = build(**params).fit(table_a[self.features_a], table_a["diameter"])
        build, self.features_b, params = CHOSEN["B"][velocity_model]
        self.model_b = build(**params).fit(table_b[self.features_b], table_b["log_velocity"])

        # Faixa de validade: a observada no treino (em mm). Fora dela os polinômios de grau alto não extrapolam.
        self.ranges = {
            "D_mm": (round(table_a.D_in.min() * 1000, 6), round(table_a.D_in.max() * 1000, 6)),
            "X_mm": (round(table_a.X.min() * 1000, 6), round(table_a.X.max() * 1000, 6)),
            "Y_mm": (0.0, round(table_b.Y.max() * 1000, 6)),
        }

    def predict(self, data):
        """data: DataFrame com D_mm, X_mm e, opcionalmente, Y_mm. Devolve uma cópia com as predições e a coluna `status`."""
        out = data.copy()
        has_y = "Y_mm" in out.columns
        status = pd.Series("ok", index=out.index)
        for column, (low, high) in self.ranges.items():
            if column in out.columns:
                outside = (out[column] < low - TOLERANCE) | (out[column] > high + TOLERANCE) | out[column].isna()
                status[outside & (status == "ok")] = f"fora da faixa de validade: {column} deve estar entre {low:.1f} e {high:.1f}"
        ok = status == "ok"

        d, x = out.loc[ok, "D_mm"] / 1000, out.loc[ok, "X_mm"] / 1000      # mm -> m (unidade do treino)
        features = pd.DataFrame({"D_in": d, "X": x, "X_over_D": x / d})
        out["diameter_mm"] = np.nan
        out.loc[ok, "diameter_mm"] = self.model_a.predict(features[self.features_a]).ravel() * 1000
        out["radius_mm"] = out["diameter_mm"] / 2

        if has_y:
            features["Y"] = out.loc[ok, "Y_mm"] / 1000
            features["Y_over_D"] = features["Y"] / d
            out["velocity_ms"] = np.nan
            out.loc[ok, "velocity_ms"] = 10 ** self.model_b.predict(features[self.features_b]).ravel()   # o modelo prevê log10(v)
            inside = (out["Y_mm"] <= out["radius_mm"]).astype("boolean")                                # ponto dentro da largura prevista do jato
            inside[~ok] = pd.NA                                                                         # sem predição, sem resposta
            out["inside_jet"] = inside
            out["velocity_reliability"] = np.where(out["Y_mm"] < CORE_Y_MM, "baixa (erro mediano 20-50%)", "melhor (erro mediano ~10%)")
            out.loc[~ok, "velocity_reliability"] = None
        out["status"] = status
        return out


def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="Colunas do CSV de entrada: D_mm, X_mm e (opcional) Y_mm. Sem Y_mm, só o diâmetro é previsto. "
               "Pontos fora da faixa de validade não são previstos e recebem o motivo na coluna `status`.")
    parser.add_argument("--model", choices=MODELS, help="usa o mesmo modelo para o diâmetro e para a velocidade")
    parser.add_argument("--diameter-model", choices=MODELS, help=f"modelo do diâmetro (padrão: {DEFAULT_DIAMETER_MODEL})")
    parser.add_argument("--velocity-model", choices=MODELS, help=f"modelo da velocidade (padrão: {DEFAULT_VELOCITY_MODEL})")
    parser.add_argument("--D", type=float, help="diâmetro do orifício (mm)")
    parser.add_argument("--X", type=float, help="distância ao orifício (mm)")
    parser.add_argument("--Y", type=float, help="distância ao eixo do jato (mm); opcional")
    parser.add_argument("--input", help="CSV de entrada para predição em lote")
    parser.add_argument("--output", help="CSV de saída do lote (padrão: imprime na tela)")
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    if args.input:
        data = pd.read_csv(args.input)
        missing = {"D_mm", "X_mm"} - set(data.columns)
        if missing:
            sys.exit(f"O CSV precisa das colunas D_mm e X_mm (faltam: {', '.join(sorted(missing))}).")
    elif args.D is not None and args.X is not None:
        row = {"D_mm": args.D, "X_mm": args.X}
        if args.Y is not None:
            row["Y_mm"] = args.Y
        data = pd.DataFrame([row])
    else:
        sys.exit("Informe --D e --X (um ponto) ou --input (lote). Use --help para ver as opções.")

    predictor = SprayJetPredictor(args.diameter_model or args.model or DEFAULT_DIAMETER_MODEL,
                                  args.velocity_model or args.model or DEFAULT_VELOCITY_MODEL)
    result = predictor.predict(data)
    if args.output:
        result.to_csv(args.output, index=False)
        print(f"{len(result)} linhas escritas em {args.output} ({int((result.status == 'ok').sum())} previstas)")
    else:
        pd.set_option("display.width", 200)
        print(result.round(3).to_string(index=False))
    return result


if __name__ == "__main__":
    main()
