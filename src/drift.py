import json
from pathlib import Path

import pandas as pd
from scipy.stats import ks_2samp

DATA_DIR = Path("data")
OUT_DIR = Path("artifacts")
DATA_DIR.mkdir(exist_ok=True)
OUT_DIR.mkdir(exist_ok=True)


def detect_drift(alpha: float = 0.05) -> dict:
    ref_path = DATA_DIR / "reference.csv"
    cur_path = DATA_DIR / "current.csv"

    if not ref_path.exists():
        raise FileNotFoundError(
            "data/reference.csv est introuvable. Lance d'abord 'python src/train.py'."
        )

    ref = pd.read_csv(ref_path)

    # Si current.csv n'existe pas encore, on simule une dérive sur 'bmi' pour la démo
    if cur_path.exists():
        cur = pd.read_csv(cur_path)
    else:
        cur = ref.copy()
        cur["bmi"] = cur["bmi"] + 0.05
        cur.to_csv(cur_path, index=False)

    details = {}
    drifted_features = []

    for col in ref.columns:
        stat, p_value = ks_2samp(ref[col], cur[col])
        is_drift = bool(p_value < alpha)
        details[col] = {
            "ks_stat": round(float(stat), 4),
            "p_value": round(float(p_value), 6),
            "drift": is_drift,
        }
        if is_drift:
            drifted_features.append(col)

    report = {
        "alpha": alpha,
        "drift_detected": len(drifted_features) > 0,
        "drifted_features": drifted_features,
        "details": details,
    }

    report_path = OUT_DIR / "drift_report.json"
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    print("Rapport de Data Drift :")
    print(json.dumps(report, indent=2))
    return report


if __name__ == "__main__":
    detect_drift()
    