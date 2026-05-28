"""
Convertit les images classées par dossier en fichier CSV.

Chaque image devient une ligne :
label,pixel_0,pixel_1,...,pixel_783

Utilisation :
    python create_csv.py
"""

from pathlib import Path
import pandas as pd
import numpy as np
from PIL import Image, ImageOps

BASE_DIR = Path(__file__).resolve().parent
DATASET_DIR = BASE_DIR / "dataset_images"
EXPORT_DIR = BASE_DIR / "exports"
OUTPUT_CSV = EXPORT_DIR / "digits_raw.csv"
IMAGE_SIZE = (28, 28)

VALID_EXTENSIONS = {".png", ".jpg", ".jpeg"}


def image_to_pixels(image_path: Path):
    """Transforme une image en liste de 784 pixels normalisés entre 0 et 1."""
    img = Image.open(image_path).convert("L")

    # Corrige les images avec fond transparent ou orientations bizarres si nécessaire.
    img = ImageOps.exif_transpose(img)

    # Redimensionnement en 28x28.
    img = img.resize(IMAGE_SIZE)

    pixels = np.array(img).astype("float32")

    # Convention choisie : fond noir = 0, écriture blanche = proche de 1.
    # Si l'image vient d'un dessin noir sur fond blanc, on inverse les couleurs.
    pixels = 255 - pixels

    # Normalisation entre 0 et 1.
    pixels = pixels / 255.0

    return pixels.flatten().tolist()


def main():
    EXPORT_DIR.mkdir(exist_ok=True)

    rows = []
    errors = []

    for label in range(10):
        folder = DATASET_DIR / str(label)

        if not folder.exists():
            print(f"Dossier manquant : {folder}")
            continue

        for image_path in folder.iterdir():
            if image_path.suffix.lower() not in VALID_EXTENSIONS:
                continue

            try:
                pixels = image_to_pixels(image_path)
                rows.append([label, image_path.name] + pixels)
            except Exception as exc:
                errors.append((str(image_path), str(exc)))

    columns = ["label", "filename"] + [f"pixel_{i}" for i in range(784)]
    df = pd.DataFrame(rows, columns=columns)
    df.to_csv(OUTPUT_CSV, index=False)

    print("CSV brut créé avec succès.")
    print(f"Fichier : {OUTPUT_CSV}")
    print(f"Nombre d'images traitées : {len(df)}")

    if not df.empty:
        print("Répartition des labels :")
        print(df["label"].value_counts().sort_index())

    if errors:
        print("\nCertaines images n'ont pas pu être traitées :")
        for path, error in errors[:10]:
            print(f"- {path} → {error}")


if __name__ == "__main__":
    main()
