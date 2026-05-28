"""
Outil simple de collecte de chiffres manuscrits.

Utilisation :
    python collect_digits_gui.py

L'utilisateur dessine un chiffre dans une zone blanche.
L'image est sauvegardée automatiquement dans dataset_images/<label>/.
"""

from pathlib import Path
from datetime import datetime
import tkinter as tk
from tkinter import messagebox
from PIL import Image, ImageDraw

BASE_DIR = Path(__file__).resolve().parent
DATASET_DIR = BASE_DIR / "dataset_images"
CANVAS_SIZE = 280
BRUSH_SIZE = 16


class DigitCollector:
    def __init__(self, root):
        self.root = root
        self.root.title("Collecte de chiffres manuscrits")
        self.root.resizable(False, False)

        self.current_label = tk.StringVar(value="0")
        self.last_x = None
        self.last_y = None

        for digit in range(10):
            (DATASET_DIR / str(digit)).mkdir(parents=True, exist_ok=True)

        self.image = Image.new("RGB", (CANVAS_SIZE, CANVAS_SIZE), "white")
        self.draw = ImageDraw.Draw(self.image)

        title = tk.Label(
            root,
            text="Dessine un chiffre, choisis son label, puis sauvegarde",
            font=("Arial", 14, "bold"),
        )
        title.pack(pady=10)

        self.canvas = tk.Canvas(
            root,
            width=CANVAS_SIZE,
            height=CANVAS_SIZE,
            bg="white",
            cursor="cross",
            highlightthickness=2,
            highlightbackground="#333",
        )
        self.canvas.pack(padx=10, pady=10)
        self.canvas.bind("<B1-Motion>", self.paint)
        self.canvas.bind("<ButtonRelease-1>", self.reset_position)

        controls = tk.Frame(root)
        controls.pack(pady=10)

        tk.Label(controls, text="Chiffre :", font=("Arial", 12)).grid(row=0, column=0, padx=5)

        label_menu = tk.OptionMenu(controls, self.current_label, *[str(i) for i in range(10)])
        label_menu.config(width=5)
        label_menu.grid(row=0, column=1, padx=5)

        save_button = tk.Button(controls, text="Sauvegarder", command=self.save_image, width=15)
        save_button.grid(row=0, column=2, padx=5)

        clear_button = tk.Button(controls, text="Effacer", command=self.clear_canvas, width=15)
        clear_button.grid(row=0, column=3, padx=5)

        self.counter_label = tk.Label(root, text=self.get_counts_text(), font=("Arial", 10))
        self.counter_label.pack(pady=5)

    def paint(self, event):
        x, y = event.x, event.y
        if self.last_x is not None and self.last_y is not None:
            self.canvas.create_line(
                self.last_x,
                self.last_y,
                x,
                y,
                width=BRUSH_SIZE,
                fill="black",
                capstyle=tk.ROUND,
                smooth=True,
            )
            self.draw.line(
                [self.last_x, self.last_y, x, y],
                fill="black",
                width=BRUSH_SIZE,
            )
        self.last_x = x
        self.last_y = y

    def reset_position(self, event=None):
        self.last_x = None
        self.last_y = None

    def clear_canvas(self):
        self.canvas.delete("all")
        self.image = Image.new("RGB", (CANVAS_SIZE, CANVAS_SIZE), "white")
        self.draw = ImageDraw.Draw(self.image)
        self.reset_position()

    def save_image(self):
        label = self.current_label.get()
        target_dir = DATASET_DIR / label
        target_dir.mkdir(parents=True, exist_ok=True)

        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        filename = target_dir / f"digit_{label}_{timestamp}.png"

        self.image.save(filename)
        self.counter_label.config(text=self.get_counts_text())
        self.clear_canvas()

        messagebox.showinfo("Image sauvegardée", f"Image enregistrée dans :\n{filename}")

    def get_counts_text(self):
        counts = []
        for digit in range(10):
            folder = DATASET_DIR / str(digit)
            count = len(list(folder.glob("*.png"))) + len(list(folder.glob("*.jpg"))) + len(list(folder.glob("*.jpeg")))
            counts.append(f"{digit}: {count}")
        return "Images collectées → " + " | ".join(counts)


if __name__ == "__main__":
    root = tk.Tk()
    app = DigitCollector(root)
    root.mainloop()
