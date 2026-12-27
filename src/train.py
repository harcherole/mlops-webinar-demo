import argparse
import json
from pathlib import Path

import joblib
from sklearn.datasets import fetch_california_housing
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import train_test_split

OUT_DIR = Path("artifacts")
DATA_DIR = Path("data")
OUT_DIR.mkdir(exist_ok=True)
DATA_DIR.mkdir(exist_ok=True)


def main(max_iter: int = 200, max_depth: int = 8, learning_rate: float = 0.08) -> dict:
    dataset = fetch_california_housing(as_frame=True)
    df = dataset.frame
    X = df.drop(columns=["MedHouseVal"])
    y = df["MedHouseVal"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    ref_path = DATA_DIR / "reference.csv"
    if not ref_path.exists():
        X_train.sample(n=min(len(X_train), 5000), random_state=42).to_csv(
            ref_path, index=False
        )

    model = HistGradientBoostingRegressor(
        max_iter=max_iter,
        max_depth=max_depth,
        learning_rate=learning_rate,
        random_state=42,
    )
    model.fit(X_train, y_train)

    preds = model.predict(X_test)
    mae = float(mean_absolute_error(y_test, preds))
    r2 = float(r2_score(y_test, preds))

    metrics = {
        "dataset": "fetch_california_housing",
        "model": "HistGradientBoostingRegressor",
        "max_iter": max_iter,
        "max_depth": max_depth,
        "learning_rate": learning_rate,
        "mae": round(mae, 4),
        "r2": round(r2, 4),
    }

    joblib.dump(model, OUT_DIR / "model.joblib")
    (OUT_DIR / "metrics.json").write_text(
        json.dumps(metrics, indent=2), encoding="utf-8"
    )

    print("Entraînement terminé :")
    print(json.dumps(metrics, indent=2))
    return metrics


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--max-iter", type=int, default=200)
    parser.add_argument("--max-depth", type=int, default=8)
    parser.add_argument("--learning-rate", type=float, default=0.08)
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    main(
        max_iter=args.max_iter,
        max_depth=args.max_depth,
        learning_rate=args.learning_rate,
    )
