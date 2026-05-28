"""
Script bonus : exécute automatiquement les étapes principales.

Attention : il faut d'abord avoir collecté des images dans dataset_images/.

Utilisation :
    python 01_pipeline_complet.py
"""

import subprocess
import sys
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent

steps = [
    "create_csv.py",
    "clean_data.py",
    "train_model.py",
]

for step in steps:
    print("\n" + "=" * 60)
    print(f"Exécution : {step}")
    print("=" * 60)
    subprocess.run([sys.executable, str(BASE_DIR / step)], check=True)

print("\nPipeline terminé.")
print("Tu peux maintenant tester une image avec :")
print("python test_model.py test_images/test_digit_5.png")
