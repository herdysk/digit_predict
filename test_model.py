"""
Teste le modèle avec une nouvelle image.

Utilisation :
    python test_model.py test_images/test_digit_5.png
"""

from pathlib import Path
import sys
import numpy as np
import pandas as pd
import joblib
from PIL import Image, ImageOps

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "models" / "digit_model.pkl"
IMAGE_SIZE = (28, 28)


def image_to_dataframe(image_path: Path):
    img = Image.open(image_path).convert("L")
    img = ImageOps.exif_transpose(img)
    img = img.resize(IMAGE_SIZE)

    pixels = np.array(img).astype("float32")
    pixels = 255 - pixels
    pixels = pixels / 255.0

    columns = [f"pixel_{i}" for i in range(784)]
    return pd.DataFrame([pixels.flatten()], columns=columns)


def main():
    if len(sys.argv) < 2:
        print("Utilisation : python test_model.py chemin/vers/image.png")
        print("Exemple : python test_model.py test_images/test_digit_5.png")
        return

    image_path = Path(sys.argv[1])

    if not image_path.exists():
        raise FileNotFoundError(f"Image introuvable : {image_path}")

    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            "Modèle introuvable. Lance d'abord : python train_model.py"
        )

    model = joblib.load(MODEL_PATH)
    X = image_to_dataframe(image_path)

    prediction = model.predict(X)[0]

    print(f"Image testée : {image_path}")
    print(f"Chiffre reconnu : {prediction}")

    if hasattr(model, "predict_proba"):
        probabilities = model.predict_proba(X)[0]
        classes = model.classes_
        ranking = sorted(zip(classes, probabilities), key=lambda item: item[1], reverse=True)

        print("\nProbabilités :")
        for digit, proba in ranking:
            print(f"{digit} : {proba:.2%}")


if __name__ == "__main__":
    main()
