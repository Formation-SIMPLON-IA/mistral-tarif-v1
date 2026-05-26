"""Train mistral-tarif-v1 — Régression linéaire simple sur Bike Sharing.

Modèle historique 2024, déployé en production chez Mistral Assurances.
Conservé tel quel pour M4-B1 (à challenger par les apprenants).

Démarche 2024, basique :
- Pas de validation croisée — split simple `train_test_split`
- LinearRegression sans régularisation
- Features brutes (pas de feature engineering saisonnier, pas d'encodage
  cyclique de l'heure ou du mois)
- Métrique rapportée : R² seul (RMSE non documentée)
- Encodage `season` numérique 1-4 (ordinal arbitraire — anti-pattern)

Run::

    python src/train_v1.py
"""
from __future__ import annotations

import json
import platform
from datetime import datetime, timezone
from pathlib import Path

import joblib
import sklearn
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score, mean_absolute_error, root_mean_squared_error
from sklearn.model_selection import train_test_split

RANDOM_STATE: int = 42
DATA_PATH: Path = Path(__file__).parent.parent / "data" / "bike_sharing.csv"
MODELS_DIR: Path = Path(__file__).parent.parent / "models"

# Features 2024 — démarche basique (pas de feature engineering saisonnier,
# pas d'encodage cyclique des cycliques hour/month)
FEATURES_V1: list[str] = [
    "season",
    "year",
    "month",
    "hour",
    "is_holiday",
    "weekday",
    "is_working_day",
    "weather",
    "temperature_norm",
    "humidity_norm",
    "windspeed_norm",
]
TARGET: str = "total_rentals"


def main() -> None:
    """Train la baseline 2024 et persist le modèle."""
    MODELS_DIR.mkdir(exist_ok=True)
    df = pd.read_csv(DATA_PATH)

    # Encodage manuel des saisons (LabelEncoder ad-hoc 2024)
    df["season"] = df["season"].map({"winter": 1, "spring": 2, "summer": 3, "fall": 4})

    X = df[FEATURES_V1]
    y = df[TARGET]

    # /!\ Démarche 2024 : split simple, pas de cross-validation
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=RANDOM_STATE
    )

    model = LinearRegression()
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)

    r2 = r2_score(y_test, y_pred)
    mae = mean_absolute_error(y_test, y_pred)
    rmse = root_mean_squared_error(y_test, y_pred)

    print("=== Métriques mistral-tarif-v1 (test split 20%) ===\n")
    print(f"R²   : {r2:.4f}")
    print(f"MAE  : {mae:.2f}")
    print(f"RMSE : {rmse:.2f}")
    print()
    print("Démarche 2024 basique — sous-capte la saisonnalité (cf. note Inès).")

    # Persistance
    model_path = MODELS_DIR / "mistral_tarif_v1.joblib"
    joblib.dump(model, model_path, compress=3)

    metadata = {
        "model_name": "mistral_tarif_v1",
        "version": "1.0.0",
        "trained_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "sklearn_version": sklearn.__version__,
        "python_version": platform.python_version(),
        "random_state": RANDOM_STATE,
        "features": FEATURES_V1,
        "target": TARGET,
        "metrics_test_split": {
            "r2": float(r2),
            "mae": float(mae),
            "rmse": float(rmse),
        },
        "notes": [
            "Démarche 2024 — split simple, pas de CV, LinearRegression sans régularisation.",
            "Encodage `season` ordinal 1-4 (anti-pattern — distance arbitraire entre saisons).",
            "Pas d'encodage cyclique de hour/month (sous-capte la saisonnalité).",
            "Inès Tabet soupçonne la sous-performance sur pic printemps-été 2024-2025.",
        ],
    }
    meta_path = MODELS_DIR / "mistral_tarif_v1.json"
    with meta_path.open("w") as f:
        json.dump(metadata, f, indent=2)

    print(f"\n✓ Modèle persisté → {model_path}")
    print(f"✓ Métadonnées    → {meta_path}")


if __name__ == "__main__":
    main()
