import pytest
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from neurocardilex.config import FEATURES
from neurocardilex.predict import CardioRiskModel, risk_level


@pytest.mark.parametrize("p, expected", [
    (0.0, "LOW"), (0.34, "LOW"), (0.35, "MODERATE"), (0.5, "MODERATE-HIGH"),
    (0.749, "MODERATE-HIGH"), (0.75, "HIGH"), (1.0, "HIGH"),
])
def test_risk_level_bands(p, expected):
    assert risk_level(p) == expected


def test_risk_level_rejects_invalid():
    with pytest.raises(ValueError):
        risk_level(1.5)


@pytest.fixture
def fitted(synthetic_df):
    X, y = synthetic_df[FEATURES], synthetic_df["cardio"]
    scaler = StandardScaler().fit(X)
    model = LogisticRegression(max_iter=500).fit(scaler.transform(X), y)
    return CardioRiskModel(model, scaler, FEATURES, name="LR")


HIGH = dict(age=65, gender=2, height=170, weight=95, ap_hi=178, ap_lo=110,
            cholesterol=3, gluc=2, smoke=1, alco=0, active=0)
LOW = dict(age=32, gender=1, height=165, weight=58, ap_hi=110, ap_lo=70,
           cholesterol=1, gluc=1, smoke=0, alco=0, active=1)


def test_predict_orders_risk_sensibly(fitted):
    hi, lo = fitted.predict(HIGH), fitted.predict(LOW)
    assert hi.probability > lo.probability
    assert hi.prediction == 1 and lo.prediction == 0
    assert set(hi.as_dict()) == {"prediction", "probability", "risk_level"}


def test_missing_field_raises(fitted):
    with pytest.raises(ValueError, match="Missing"):
        fitted.predict({"age": 50})


def test_save_load_roundtrip(fitted, tmp_path):
    path = fitted.save(tmp_path / "m.joblib")
    again = CardioRiskModel.load(path)
    assert again.predict(HIGH).probability == pytest.approx(fitted.predict(HIGH).probability)
