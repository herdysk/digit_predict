"""
Entraîne un modèle de reconnaissance de chiffres manuscrits.

Utilisation :
    python train_model.py
"""

from pathlib import Path
import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

BASE_DIR = Path(__file__).resolve().parent
CLEAN_CSV = BASE_DIR / "exports" / "digits_clean.csv"
MODEL_DIR = BASE_DIR / "models"
MODEL_PATH = MODEL_DIR / "digit_model.pkl"
REPORT_PATH = MODEL_DIR / "training_report.txt"


def main():
    if not CLEAN_CSV.exists():
        raise FileNotFoundError(
            "Le fichier digits_clean.csv est introuvable. Lance d'abord : python clean_data.py"
        )

    df = pd.read_csv(CLEAN_CSV)

    if df.empty:
        raise ValueError("Le CSV propre est vide. Collecte d'abord des images.")

    pixel_columns = [col for col in df.columns if col.startswith("pixel_")]

    X = df[pixel_columns]
    y = df["label"]

    label_counts = y.value_counts()
    min_count = label_counts.min()

    if len(label_counts) < 2:
        raise ValueError("Il faut au moins deux classes différentes pour entraîner un modèle.")

    if min_count < 2:
        raise ValueError(
            "Chaque chiffre doit avoir au moins 2 images pour pouvoir séparer train/test correctement."
        )

    stratify = y if min_count >= 2 else None

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
        stratify=stratify,
    )

    model = RandomForestClassifier(
        n_estimators=150,
        random_state=42,
        class_weight="balanced",
    )

    print("Entraînement du modèle...")
    model.fit(X_train, y_train)

    print("Évaluation du modèle...")
    y_pred = model.predict(X_test)

    accuracy = accuracy_score(y_test, y_pred)
    report = classification_report(y_test, y_pred, zero_division=0)
    matrix = confusion_matrix(y_test, y_pred)

    print("Accuracy :", round(accuracy, 4))
    print("\nRapport de classification :")
    print(report)
    print("Matrice de confusion :")
    print(matrix)

    MODEL_DIR.mkdir(exist_ok=True)
    joblib.dump(model, MODEL_PATH)

    with open(REPORT_PATH, "w", encoding="utf-8") as f:
        f.write(f"Accuracy: {accuracy}\n\n")
        f.write("Rapport de classification:\n")
        f.write(report)
        f.write("\nMatrice de confusion:\n")
        f.write(str(matrix))
        f.write("\n\nRépartition des labels:\n")
        f.write(str(label_counts.sort_index()))

    print(f"\nModèle sauvegardé dans : {MODEL_PATH}")
    print(f"Rapport sauvegardé dans : {REPORT_PATH}")


if __name__ == "__main__":
    main()
