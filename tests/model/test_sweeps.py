import numpy as np
import pandas as pd
import pytest

from src.model.train_pcr import build_pcr, pcr_sweep
from src.model.train_pls import build_pls, pls_sweep


@pytest.fixture
def data():
    rng = np.random.default_rng(0)
    X = pd.DataFrame(rng.uniform(1, 5, size=(80, 2)), columns=["a", "b"])
    y = pd.Series(np.sin(X.a) + 0.3 * X.a * X.b + 0.05 * rng.normal(size=80))
    return X.iloc[:60], y.iloc[:60], X.iloc[60:]


@pytest.mark.parametrize("k", [1, 3, 6])
def test_pcr_sweep_matches_pipeline(data, k):
    X_train, y_train, X_test = data
    sweep = pcr_sweep(X_train, y_train, X_test, degree=3, max_components=9)
    direct = build_pcr(3, k).fit(X_train, y_train).predict(X_test)
    assert sweep[:, k - 1] == pytest.approx(direct, abs=1e-8)


@pytest.mark.parametrize("k", [1, 3, 6])
def test_pls_sweep_matches_pipeline(data, k):
    X_train, y_train, X_test = data
    sweep = pls_sweep(X_train, y_train, X_test, degree=3, max_components=9)
    direct = build_pls(3, k).fit(X_train, y_train).predict(X_test).ravel()
    assert sweep[:, k - 1] == pytest.approx(direct, abs=1e-6)
