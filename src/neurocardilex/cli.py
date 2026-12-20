"""Command-line interface.

    neurocardilex train   [--data PATH] [--out DIR] [--models ...] [--sample N] [--no-plots]
    neurocardilex predict --age 55 --gender 2 --height 170 --weight 90 --ap-hi 180 ...
"""

from __future__ import annotations

import argparse
import json
import logging
import sys

from . import __version__
from .config import DEFAULT_DATA_PATH, DEFAULT_OUTPUT_DIR, RANDOM_STATE, TEST_SIZE


def _train(args: argparse.Namespace) -> int:
    from .pipeline import run

    result = run(args.data, args.out, test_size=args.test_size, random_state=args.seed,
                 models=args.models, sample=args.sample, make_plots=not args.no_plots)
    cols = ["Accuracy", "Precision", "Recall", "Specificity", "F1", "ROC-AUC", "MCC"]
    print("\n" + result.metrics[cols].round(4).to_string())
    print(f"\nBest model (by F1): {result.best_model_name}")
    print(f"Artifacts written to: {args.out}")
    return 0


def _predict(args: argparse.Namespace) -> int:
    from .predict import CardioRiskModel

    model = CardioRiskModel.load(args.model)
    patient = {
        "age": args.age, "gender": args.gender, "height": args.height, "weight": args.weight,
        "ap_hi": args.ap_hi, "ap_lo": args.ap_lo, "cholesterol": args.cholesterol,
        "gluc": args.gluc, "smoke": int(args.smoke), "alco": int(args.alco),
        "active": int(args.active),
    }
    out = {"model": model.name, **model.predict(patient).as_dict()}
    print(json.dumps(out, indent=2))
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="neurocardilex",
                                description="Cardiovascular disease risk prediction.")
    p.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    p.add_argument("-v", "--verbose", action="store_true", help="log progress")
    sub = p.add_subparsers(dest="command", required=True)

    t = sub.add_parser("train", help="run the full benchmark and save the best model")
    t.add_argument("--data", default=str(DEFAULT_DATA_PATH), help="path to cardio_train.csv")
    t.add_argument("--out", default=str(DEFAULT_OUTPUT_DIR), help="output directory")
    t.add_argument("--test-size", type=float, default=TEST_SIZE)
    t.add_argument("--seed", type=int, default=RANDOM_STATE)
    t.add_argument("--models", nargs="+", metavar="NAME",
                   help='subset of models, e.g. --models "Random Forest" "Stacking Ensemble"')
    t.add_argument("--sample", type=int, help="subsample N cleaned rows (quick experiments)")
    t.add_argument("--no-plots", action="store_true", help="skip figure generation")
    t.set_defaults(func=_train)

    q = sub.add_parser("predict", help="score a single patient with a saved model")
    q.add_argument("--model", default=str(DEFAULT_OUTPUT_DIR / "model.joblib"))
    q.add_argument("--age", type=int, required=True, help="years")
    q.add_argument("--gender", type=int, choices=[1, 2], required=True, help="1=female, 2=male")
    q.add_argument("--height", type=float, required=True, help="cm")
    q.add_argument("--weight", type=float, required=True, help="kg")
    q.add_argument("--ap-hi", type=int, required=True, help="systolic BP (mmHg)")
    q.add_argument("--ap-lo", type=int, required=True, help="diastolic BP (mmHg)")
    q.add_argument("--cholesterol", type=int, choices=[1, 2, 3], default=1)
    q.add_argument("--gluc", type=int, choices=[1, 2, 3], default=1)
    q.add_argument("--smoke", action="store_true")
    q.add_argument("--alco", action="store_true")
    q.add_argument("--active", action="store_true")
    q.set_defaults(func=_predict)
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    logging.basicConfig(level=logging.INFO if args.verbose else logging.WARNING,
                        format="%(asctime)s %(levelname)s %(message)s")
    return args.func(args)


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
