import numpy as np
import pytest
from src.data.build_model_tables import (
    jet_radius, build_diameter_table, build_velocity_table, load_database, Y_MAX,
)


def test_jet_radius_interpolates_in_log():
    r = np.array([0.0, 1.0, 2.0])
    v = np.array([100.0, 10.0, 1.0])                        # limiar de 5% = 5, entre v=10 e v=1
    a = (np.log(5.0) - np.log(10.0)) / (np.log(1.0) - np.log(10.0))
    assert jet_radius(r, v, 0.05) == pytest.approx(1.0 + a)


def test_jet_radius_returns_nan_when_never_crosses():
    r = np.array([0.0, 1.0, 2.0])
    v = np.array([100.0, 90.0, 80.0])                       # nunca chega a 5% do eixo
    assert np.isnan(jet_radius(r, v, 0.05))


@pytest.fixture(scope="module")
def database():
    return load_database()


def test_diameter_table_has_one_row_per_line(database):
    table = build_diameter_table(database)
    assert len(table) == 360                                # 36 simulações x 10 Lines
    assert table.diameter.notna().all()
    assert table.diameter.min() > 0


def test_velocity_table_cuts_y_and_balances_lines(database):
    table = build_velocity_table(database)
    assert table.Y.max() <= Y_MAX + 1e-9
    assert set(table.groupby(["simulation", "X"]).size()) == {33}   # toda Line com 33 pontos
    assert len(table) == 11880
    assert np.allclose(table.log_velocity, np.log10(table.Velocity))
