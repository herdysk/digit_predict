"""
Reconnaissance de chiffres manuscrits en direct avec la webcam.

Utilisation :
    python webcam_predict.py

Options utiles :
    python webcam_predict.py --camera 1
    python webcam_predict.py --min-area 300

Touches :
    q : quitter
    s : sauvegarder l'image 28x28 prétraitée dans test_images/

Important :
    Avant d'utiliser ce script, il faut avoir entraîné le modèle :
        python create_csv.py
        python clean_data.py
        python train_model.py
"""

from pathlib import Path
from datetime import datetime
import argparse

import cv2
import joblib
import numpy as np
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "models" / "digit_model.pkl"
TEST_IMAGES_DIR = BASE_DIR / "test_images"
IMAGE_SIZE = 28


def preprocess_roi(roi, min_area=250):
    """
    Prépare l'image de la webcam pour qu'elle ressemble aux données d'entraînement :
    - entrée : image couleur d'une zone de la caméra
    - sortie : tableau 28x28 normalisé, fond noir et chiffre blanc
    """
    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    gray = cv2.GaussianBlur(gray, (5, 5), 0)

    # Feuille blanche + chiffre sombre => on inverse : chiffre blanc sur fond noir.
    _, thresh = cv2.threshold(
        gray,
        0,
        255,
        cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU,
    )

    # Nettoyage léger du bruit.
    kernel = np.ones((3, 3), np.uint8)
    thresh = cv2.morphologyEx(thresh, cv2.MORPH_OPEN, kernel)

    contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    if not contours:
        return None, thresh

    largest = max(contours, key=cv2.contourArea)
    area = cv2.contourArea(largest)

    if area < min_area:
        return None, thresh

    x, y, w, h = cv2.boundingRect(largest)

    digit = thresh[y:y + h, x:x + w]

    # On met le chiffre dans un carré avec marge pour imiter MNIST / notre dataset 28x28.
    side = max(w, h)
    margin = int(side * 0.35)
    canvas_size = side + margin * 2
    canvas = np.zeros((canvas_size, canvas_size), dtype=np.uint8)

    x_offset = (canvas_size - w) // 2
    y_offset = (canvas_size - h) // 2
    canvas[y_offset:y_offset + h, x_offset:x_offset + w] = digit

    resized = cv2.resize(canvas, (IMAGE_SIZE, IMAGE_SIZE), interpolation=cv2.INTER_AREA)
    normalized = resized.astype("float32") / 255.0

    return normalized, resized


def predict_digit(model, image_28x28):
    pixels = image_28x28.flatten()
    columns = [f"pixel_{i}" for i in range(IMAGE_SIZE * IMAGE_SIZE)]
    X = pd.DataFrame([pixels], columns=columns)

    prediction = model.predict(X)[0]
    confidence = None

    if hasattr(model, "predict_proba"):
        probabilities = model.predict_proba(X)[0]
        confidence = float(np.max(probabilities))

    return prediction, confidence


def draw_interface(frame, roi_box, prediction, confidence, detected):
    x1, y1, x2, y2 = roi_box

    color = (0, 255, 0) if detected else (0, 165, 255)
    cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)

    cv2.putText(
        frame,
        "Place la feuille dans le carre - q: quitter - s: sauvegarder",
        (20, 35),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (255, 255, 255),
        2,
    )

    if prediction is not None:
        text = f"Chiffre reconnu : {prediction}"
        if confidence is not None:
            text += f"  ({confidence * 100:.1f}%)"

        cv2.putText(
            frame,
            text,
            (20, 80),
            cv2.FONT_HERSHEY_SIMPLEX,
            1.0,
            (0, 255, 0),
            3,
        )
    else:
        cv2.putText(
            frame,
            "Aucun chiffre detecte",
            (20, 80),
            cv2.FONT_HERSHEY_SIMPLEX,
            1.0,
            (0, 165, 255),
            3,
        )


def main():
    parser = argparse.ArgumentParser(description="Reconnaissance de chiffres avec webcam")
    parser.add_argument("--camera", type=int, default=0, help="Index de la camera. Par defaut : 0")
    parser.add_argument("--min-area", type=int, default=250, help="Surface minimale du chiffre detecte")
    args = parser.parse_args()

    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Modele introuvable : {MODEL_PATH}\n"
            "Lance d'abord : python create_csv.py, python clean_data.py, puis python train_model.py"
        )

    model = joblib.load(MODEL_PATH)

    cap = cv2.VideoCapture(args.camera)

    if not cap.isOpened():
        raise RuntimeError(
            "Impossible d'ouvrir la webcam. "
            "Essaie : python webcam_predict.py --camera 1, ou autorise la camera dans les reglages du systeme."
        )

    TEST_IMAGES_DIR.mkdir(exist_ok=True)

    last_processed = None
    last_prediction = None
    last_confidence = None

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        frame = cv2.flip(frame, 1)
        height, width = frame.shape[:2]

        # Zone centrale carrée.
        box_size = int(min(width, height) * 0.55)
        x1 = (width - box_size) // 2
        y1 = (height - box_size) // 2
        x2 = x1 + box_size
        y2 = y1 + box_size

        roi = frame[y1:y2, x1:x2]
        processed, threshold_preview = preprocess_roi(roi, min_area=args.min_area)

        detected = processed is not None

        if detected:
            last_processed = processed
            last_prediction, last_confidence = predict_digit(model, processed)
        else:
            last_prediction = None
            last_confidence = None

        draw_interface(
            frame,
            roi_box=(x1, y1, x2, y2),
            prediction=last_prediction,
            confidence=last_confidence,
            detected=detected,
        )

        cv2.imshow("Reconnaissance chiffres manuscrits - Webcam", frame)

        # Fenêtre de debug : montre ce que le modèle voit réellement.
        if detected:
            preview = cv2.resize((processed * 255).astype("uint8"), (280, 280), interpolation=cv2.INTER_NEAREST)
            cv2.imshow("Image envoyee au modele 28x28", preview)
        else:
            debug = cv2.resize(threshold_preview, (280, 280), interpolation=cv2.INTER_NEAREST)
            cv2.imshow("Image envoyee au modele 28x28", debug)

        key = cv2.waitKey(1) & 0xFF

        if key == ord("q"):
            break

        if key == ord("s") and last_processed is not None:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
            output_path = TEST_IMAGES_DIR / f"webcam_capture_{timestamp}.png"
            cv2.imwrite(str(output_path), (last_processed * 255).astype("uint8"))
            print(f"Image sauvegardee : {output_path}")

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
