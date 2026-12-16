import numpy as np
import pandas as pd
import pytest

from src.data.build_model_tables import load_database, build_diameter_table
from src.model.predict import SprayJetPredictor, main


@pytest.fixture(scope="module")
def predictor():
    return SprayJetPredictor()


def test_diameter_matches_training_label(predictor):
    table = build_diameter_table(load_database())
    row = table[(table.simulation == "d6") & (table.X == 0.0505)].iloc[0]
    out = predictor.predict(pd.DataFrame({"D_mm": [6.0], "X_mm": [50.5]}))
    assert out.diameter_mm.iloc[0] == pytest.approx(row.diameter * 1000, abs=1.0)    # dentro de 1 mm do rótulo


def test_axis_velocity_is_near_outlet_velocity(predictor):
    out = predictor.predict(pd.DataFrame({"D_mm": [9.0], "X_mm": [10.5], "Y_mm": [0.0]}))
    assert out.velocity_ms.iloc[0] == pytest.approx(320, rel=0.3)                    # núcleo de 320 m/s (X/D ~ 1)
    assert out.status.iloc[0] == "ok"


def test_out_of_range_rows_are_not_predicted(predictor):
    data = pd.DataFrame({"D_mm": [1.0, 5.0, 5.0], "X_mm": [40, 500, 40], "Y_mm": [5, 5, 5]})
    out = predictor.predict(data)
    assert out.diameter_mm.isna().tolist() == [True, True, False]
    assert out.velocity_ms.isna().tolist() == [True, True, False]
    assert out.status.iloc[0].startswith("fora da faixa") and out.status.iloc[2] == "ok"


def test_without_y_only_diameter_is_predicted(predictor):
    out = predictor.predict(pd.DataFrame({"D_mm": [5.0], "X_mm": [40.0]}))
    assert "velocity_ms" not in out.columns and np.isfinite(out.diameter_mm.iloc[0])


def test_batch_csv_roundtrip(tmp_path, predictor):
    source, target = tmp_path / "in.csv", tmp_path / "out.csv"
    pd.DataFrame({"D_mm": [3.0, 8.0], "X_mm": [20.5, 70.5], "Y_mm": [0.0, 12.2]}).to_csv(source, index=False)
    main(["--input", str(source), "--output", str(target), "--model", "MLR"])
    result = pd.read_csv(target)
    assert len(result) == 2 and result.status.eq("ok").all()
    assert {"diameter_mm", "radius_mm", "velocity_ms", "inside_jet"} <= set(result.columns)


def test_unknown_model_raises():
    with pytest.raises(ValueError):
        SprayJetPredictor(diameter_model="RF")


def test_range_limits_are_inclusive(predictor):
    data = pd.DataFrame({"D_mm": [2.8, 9.8], "X_mm": [0.5, 90.5], "Y_mm": [0.0, 196.0]})
    assert predictor.predict(data).status.eq("ok").all()                   # os extremos do treino (D = 9,8 mm caía fora por ponto flutuante)


def test_velocity_reliability_flags_core_region(predictor):
    out = predictor.predict(pd.DataFrame({"D_mm": [5.0, 5.0], "X_mm": [40.5, 40.5], "Y_mm": [5.0, 60.0]}))
    assert out.velocity_reliability.iloc[0].startswith("baixa") and out.velocity_reliability.iloc[1].startswith("melhor")
