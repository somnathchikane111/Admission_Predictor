import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
import numpy as np, pandas as pd
from cutoff_ml import GradientBoostingRegressor, parse_category, normalize
from cutoff_ml.model import chance, eligible_keys

def test_gbm_learns():
    rng = np.random.default_rng(1); X = rng.normal(size=(2000, 4))
    y = 3 * X[:, 0] + np.sin(2 * X[:, 1]) + (X[:, 2] > 0) * 2
    m = GradientBoostingRegressor(n_estimators=80).fit(X[:1500], y[:1500])
    r2 = 1 - ((y[1500:] - m.predict(X[1500:])) ** 2).sum() / ((y[1500:] - y[1500:].mean()) ** 2).sum()
    assert r2 > 0.9, r2

def test_parse():
    assert parse_category("GOBCS") == ("G", "OBC", "S", "GOBC")
    assert parse_category("PWDROBCS")[:3] == ("PWDR", "OBC", "S")
    assert parse_category("LSEBCH")[:3] == ("L", "SEBC", "H")
    assert parse_category("TFWS") == ("SP", "TFWS", "", "TFWS")

def test_chance_monotone():
    assert chance(95, 90, 2.5) > chance(90, 90, 2.5) > chance(85, 90, 2.5)
    assert abs(chance(90, 90, 2.5) - 0.5) < 1e-9

def test_eligible():
    assert eligible_keys("LOBC") == ["LOBC", "LOPEN", "GOPEN"]
    assert eligible_keys("GOPEN") == ["GOPEN"]

def test_missing_column_error():
    try: normalize(pd.DataFrame({"a": [1]})); assert False
    except ValueError as e: assert "Missing required" in str(e)

if __name__ == "__main__":
    for f in [test_gbm_learns, test_parse, test_chance_monotone, test_eligible, test_missing_column_error]: f()
    print("MODEL TESTS OK")
