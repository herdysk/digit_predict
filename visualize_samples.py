"""
Affiche quelques images depuis le CSV propre.

Utilisation :
    python visualize_samples.py
"""

from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt

BASE_DIR = Path(__file__).resolve().parent
CLEAN_CSV = BASE_DIR / "exports" / "digits_clean.csv"


def main():
    if not CLEAN_CSV.exists():
        raise FileNotFoundError(
            "Le fichier digits_clean.csv est introuvable. Lance d'abord : python clean_data.py"
        )

    df = pd.read_csv(CLEAN_CSV)
    pixel_columns = [col for col in df.columns if col.startswith("pixel_")]

    if df.empty:
        raise ValueError("Le CSV propre est vide.")

    samples = df.sample(min(12, len(df)), random_state=42)

    plt.figure(figsize=(10, 6))

    for index, (_, row) in enumerate(samples.iterrows(), start=1):
        image = row[pixel_columns].values.reshape(28, 28)
        label = int(row["label"])

        plt.subplot(3, 4, index)
        plt.imshow(image, cmap="gray")
        plt.title(f"Label : {label}")
        plt.axis("off")

    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    main()
