import json
from pathlib import Path

import joblib
from sklearn.datasets import load_diabetes
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import train_test_split

OUT_DIR = Path("artifacts")
DATA_DIR = Path("data")
OUT_DIR.mkdir(exist_ok=True)
DATA_DIR.mkdir(exist_ok=True)


def main(n_estimators: int = 100, max_depth: int = 6) -> dict:
    # Chargement du jeu de donnÃ©es intÃ©grÃ© Ã  scikit-learn
    dataset = load_diabetes(as_frame=True)
    df = dataset.frame
    X = df.drop(columns=["target"])
    y = df["target"]
    print(X)
    print("Target")
    print(y)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    # Sauvegarde du jeu de rÃ©fÃ©rence pour la dÃ©tection de data drift
    ref_path = DATA_DIR / "reference.csv"
    if not ref_path.exists():
        X_train.to_csv(ref_path, index=False)

    # EntraÃ®nement du modÃ¨le
    model = RandomForestRegressor(
        n_estimators=n_estimators,
        max_depth=max_depth,
        random_state=42,
    )
    model.fit(X_train, y_train)

    # Ã‰valuation
    preds = model.predict(X_test)
    mae = float(mean_absolute_error(y_test, preds))
    r2 = float(r2_score(y_test, preds))

    metrics = {
        "n_estimators": n_estimators,
        "max_depth": max_depth,
        "mae": round(mae, 3),
        "r2": round(r2, 4),
    }

    # Sauvegarde des artefacts
    joblib.dump(model, OUT_DIR / "model.joblib")
    (OUT_DIR / "metrics.json").write_text(
        json.dumps(metrics, indent=2), encoding="utf-8"
    )

    print("EntraÃ®nement terminÃ© avec succÃ¨s :")
    print(json.dumps(metrics, indent=2))
    return metrics


if __name__ == "__main__":
    main()
