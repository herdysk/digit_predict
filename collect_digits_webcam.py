"""
Collecte des chiffres manuscrits avec la webcam.

Ce script permet aux étudiants de montrer une feuille à la caméra et de sauvegarder
l'image dans le bon dossier dataset_images/<chiffre>/.

Utilisation :
    python collect_digits_webcam.py

Touches :
    0 à 9 : sauvegarder l'image détectée avec ce label
    q     : quitter

Conseil :
    Utilise un marqueur noir sur une feuille blanche, avec une bonne lumière.
"""

from pathlib import Path
from datetime import datetime
import argparse

import cv2
import numpy as np

BASE_DIR = Path(__file__).resolve().parent
DATASET_DIR = BASE_DIR / "dataset_images"
IMAGE_SIZE = 280


def preprocess_for_save(roi, min_area=250):
    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    gray = cv2.GaussianBlur(gray, (5, 5), 0)

    _, thresh = cv2.threshold(
        gray,
        0,
        255,
        cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU,
    )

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

    side = max(w, h)
    margin = int(side * 0.35)
    canvas_size = side + margin * 2
    canvas = np.zeros((canvas_size, canvas_size), dtype=np.uint8)

    x_offset = (canvas_size - w) // 2
    y_offset = (canvas_size - h) // 2
    canvas[y_offset:y_offset + h, x_offset:x_offset + w] = digit

    # On sauvegarde en 280x280 pour garder une image claire.
    # create_csv.py la convertira ensuite en 28x28.
    output = cv2.resize(canvas, (IMAGE_SIZE, IMAGE_SIZE), interpolation=cv2.INTER_NEAREST)

    # create_csv.py inverse les couleurs. Donc on sauvegarde noir sur blanc,
    # pour garder la même convention que collect_digits_gui.py.
    output = 255 - output

    return output, thresh


def main():
    parser = argparse.ArgumentParser(description="Collecte webcam de chiffres manuscrits")
    parser.add_argument("--camera", type=int, default=0, help="Index de la camera. Par defaut : 0")
    parser.add_argument("--min-area", type=int, default=250, help="Surface minimale du chiffre detecte")
    args = parser.parse_args()

    for digit in range(10):
        (DATASET_DIR / str(digit)).mkdir(parents=True, exist_ok=True)

    cap = cv2.VideoCapture(args.camera)

    if not cap.isOpened():
        raise RuntimeError(
            "Impossible d'ouvrir la webcam. Essaie avec --camera 1 ou autorise la camera dans les reglages."
        )

    last_digit_image = None

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        frame = cv2.flip(frame, 1)
        height, width = frame.shape[:2]

        box_size = int(min(width, height) * 0.55)
        x1 = (width - box_size) // 2
        y1 = (height - box_size) // 2
        x2 = x1 + box_size
        y2 = y1 + box_size

        roi = frame[y1:y2, x1:x2]
        digit_image, debug = preprocess_for_save(roi, min_area=args.min_area)
        detected = digit_image is not None

        if detected:
            last_digit_image = digit_image

        color = (0, 255, 0) if detected else (0, 165, 255)
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)

        cv2.putText(
            frame,
            "Montre un chiffre. Appuie sur 0-9 pour sauvegarder, q pour quitter.",
            (20, 35),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            (255, 255, 255),
            2,
        )

        if detected:
            cv2.putText(
                frame,
                "Chiffre detecte",
                (20, 75),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.9,
                (0, 255, 0),
                3,
            )
        else:
            cv2.putText(
                frame,
                "Aucun chiffre detecte",
                (20, 75),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.9,
                (0, 165, 255),
                3,
            )

        cv2.imshow("Collecte dataset webcam", frame)

        if last_digit_image is not None:
            preview = cv2.resize(last_digit_image, (280, 280), interpolation=cv2.INTER_NEAREST)
            cv2.imshow("Image qui sera sauvegardee", preview)
        else:
            preview = cv2.resize(debug, (280, 280), interpolation=cv2.INTER_NEAREST)
            cv2.imshow("Image qui sera sauvegardee", preview)

        key = cv2.waitKey(1) & 0xFF

        if key == ord("q"):
            break

        if ord("0") <= key <= ord("9") and last_digit_image is not None:
            label = chr(key)
            target_dir = DATASET_DIR / label
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
            output_path = target_dir / f"webcam_digit_{label}_{timestamp}.png"
            cv2.imwrite(str(output_path), last_digit_image)
            print(f"Image sauvegardee pour le chiffre {label} : {output_path}")

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
