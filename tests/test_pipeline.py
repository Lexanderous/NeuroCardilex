import json

from neurocardilex.cli import main
from neurocardilex.pipeline import run


def test_end_to_end_run(raw_csv, tmp_path):
    out = tmp_path / "reports"
    res = run(raw_csv, out, models=["Logistic Regression", "Random Forest"], make_plots=True)
    assert set(res.metrics.index) == {"Logistic Regression", "Random Forest"}
    assert res.metrics["ROC-AUC"].min() > 0.7  # fixture is learnable
    for name in ["metrics.csv", "model.joblib", "summary.json", "permutation_importance.csv"]:
        assert (out / name).exists()
    assert (out / "figures" / "roc_curves.png").exists()
    summary = json.loads((out / "summary.json").read_text())
    assert summary["best_model"] == res.best_model_name


def test_cli_train_then_predict(raw_csv, tmp_path, capsys):
    out = tmp_path / "r"
    assert main(["train", "--data", str(raw_csv), "--out", str(out),
                 "--models", "Logistic Regression", "--no-plots"]) == 0
    assert main(["predict", "--model", str(out / "model.joblib"), "--age", "60",
                 "--gender", "2", "--height", "170", "--weight", "90", "--ap-hi", "170",
                 "--ap-lo", "105", "--cholesterol", "3"]) == 0
    printed = capsys.readouterr().out
    assert '"risk_level"' in printed
