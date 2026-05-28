"""
Nettoie le CSV brut avec Pandas.

Utilisation :
    python clean_data.py
"""

from pathlib import Path
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent
RAW_CSV = BASE_DIR / "exports" / "digits_raw.csv"
CLEAN_CSV = BASE_DIR / "exports" / "digits_clean.csv"


def main():
    if not RAW_CSV.exists():
        raise FileNotFoundError(
            "Le fichier digits_raw.csv est introuvable. Lance d'abord : python create_csv.py"
        )

    df = pd.read_csv(RAW_CSV)

    print("Dimensions avant nettoyage :", df.shape)

    # Supprimer les lignes complètement vides.
    df = df.dropna(how="all")

    # Vérifier que la colonne label existe.
    if "label" not in df.columns:
        raise ValueError("La colonne 'label' est absente du CSV.")

    # Garder uniquement les labels numériques entre 0 et 9.
    df["label"] = pd.to_numeric(df["label"], errors="coerce")
    df = df.dropna(subset=["label"])
    df["label"] = df["label"].astype(int)
    df = df[df["label"].between(0, 9)]

    # Vérifier les colonnes de pixels.
    pixel_columns = [col for col in df.columns if col.startswith("pixel_")]

    if len(pixel_columns) != 784:
        raise ValueError(f"Le CSV doit contenir 784 colonnes de pixels. Trouvé : {len(pixel_columns)}")

    # Convertir les pixels en nombres.
    for col in pixel_columns:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    # Supprimer les lignes avec pixels invalides.
    df = df.dropna(subset=pixel_columns)

    # Limiter les pixels entre 0 et 1.
    df[pixel_columns] = df[pixel_columns].clip(0, 1)

    # Supprimer les doublons sur les pixels et le label.
    # On ignore filename, car deux fichiers différents peuvent contenir la même image.
    df = df.drop_duplicates(subset=["label"] + pixel_columns)

    print("Dimensions après nettoyage :", df.shape)
    print("Répartition des labels :")
    print(df["label"].value_counts().sort_index())

    CLEAN_CSV.parent.mkdir(exist_ok=True)
    df.to_csv(CLEAN_CSV, index=False)

    print(f"Données nettoyées sauvegardées dans : {CLEAN_CSV}")


if __name__ == "__main__":
    main()
