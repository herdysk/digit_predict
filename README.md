# Projet : Reconnaissance de chiffres manuscrits

Objectif : créer un modèle capable de reconnaître les chiffres manuscrits de **0 à 9**.

Le projet suit ce pipeline :

```txt
Collecte des images → Conversion en CSV → Nettoyage avec Pandas → Entraînement → Test du modèle
```

---

## 1. Installation

Ouvre le terminal dans le dossier du projet, puis lance :

```bash
pip install -r requirements.txt
```

---

## 2. Structure du projet

```txt
projet_reconnaissance_chiffres/
│
├── dataset_images/
│   ├── 0/
│   ├── 1/
│   ├── 2/
│   ├── 3/
│   ├── 4/
│   ├── 5/
│   ├── 6/
│   ├── 7/
│   ├── 8/
│   └── 9/
│
├── test_images/
│   └── test_digit_5.png
│
├── models/
│
├── collect_digits_gui.py
├── create_csv.py
├── clean_data.py
├── train_model.py
├── test_model.py
├── visualize_samples.py
├── requirements.txt
└── instructions_etudiants.md
```

---

## 3. Étape 1 : collecter les données

### Option A : utiliser l’outil de dessin fourni

Lance :

```bash
python collect_digits_gui.py
```

Puis :

1. Choisis le chiffre que tu veux dessiner.
2. Dessine le chiffre dans la zone blanche.
3. Clique sur **Sauvegarder**.
4. L’image sera automatiquement enregistrée dans le bon dossier.

Exemple : si tu choisis le label `7`, l’image ira dans :

```txt
dataset_images/7/
```

### Option B : ajouter des images manuellement

Tu peux aussi mettre tes propres images PNG/JPG dans les dossiers :

```txt
dataset_images/0/
dataset_images/1/
...
dataset_images/9/
```

---

## 4. Étape 2 : créer le CSV brut

Lance :

```bash
python create_csv.py
```

Cela crée :

```txt
exports/digits_raw.csv
```

Chaque ligne représente une image :

```csv
label,pixel_0,pixel_1,...,pixel_783
5,0.0,0.0,...,0.76
```

Une image est redimensionnée en **28 x 28 pixels**, donc elle donne **784 valeurs**.

---

## 5. Étape 3 : nettoyer avec Pandas

Lance :

```bash
python clean_data.py
```

Cela crée :

```txt
exports/digits_clean.csv
```

Le script :

- supprime les doublons ;
- supprime les lignes vides ;
- vérifie les labels entre 0 et 9 ;
- vérifie que les pixels sont entre 0 et 1 ;
- affiche la répartition des chiffres.

---

## 6. Étape 4 : visualiser quelques images

Lance :

```bash
python visualize_samples.py
```

Ce script affiche quelques images depuis le CSV propre pour vérifier que les données sont correctes.

---

## 7. Étape 5 : entraîner le modèle

Lance :

```bash
python train_model.py
```

Cela entraîne un modèle `RandomForestClassifier` et sauvegarde le modèle ici :

```txt
models/digit_model.pkl
```

---

## 8. Étape 6 : tester une image

Un exemple d’image est déjà fourni :

```txt
test_images/test_digit_5.png
```

Lance :

```bash
python test_model.py test_images/test_digit_5.png
```

Tu peux aussi tester une autre image :

```bash
python test_model.py chemin/vers/mon_image.png
```

---

## 9. Conseil pour les étudiants

Pour obtenir un résultat correct, il faut assez d’images.

```txt
Minimum : 20 images par chiffre
Correct : 100 images par chiffre
Très bien : 500 images par chiffre ou plus
```

Pour un exercice en classe, commence avec :

```txt
10 chiffres x 50 images = 500 images
```

---

## 10. Ordre recommandé d’exécution

```bash
python collect_digits_gui.py
python create_csv.py
python clean_data.py
python visualize_samples.py
python train_model.py
python test_model.py test_images/test_digit_5.png
```

## Utiliser la webcam pour reconnaître un chiffre en direct

Après avoir collecté les images, créé le CSV, nettoyé les données et entraîné le modèle :

```bash
python webcam_predict.py
```

Montre une feuille blanche avec un chiffre écrit au marqueur noir dans le carré affiché à l'écran.
Le programme affiche ensuite le chiffre reconnu directement sur l'image de la webcam.

Touches utiles :

```txt
q : quitter
s : sauvegarder l'image 28x28 prétraitée dans test_images/
```

Si la webcam ne s'ouvre pas, essaie :

```bash
python webcam_predict.py --camera 1
```

Sur Mac, il faut parfois autoriser l'accès caméra dans :

```txt
Réglages Système > Confidentialité et sécurité > Appareil photo
```

## Collecter les données directement avec la webcam

Pour que le modèle soit plus précis avec une vraie feuille filmée par caméra, il est conseillé de collecter aussi des images via webcam :

```bash
python collect_digits_webcam.py
```

Montre un chiffre dans le carré, puis appuie sur la touche du chiffre correspondant : `0`, `1`, `2`, ..., `9`.
L'image sera enregistrée automatiquement dans `dataset_images/<chiffre>/`.

Ensuite, relance le pipeline :

```bash
python create_csv.py
python clean_data.py
python train_model.py
python webcam_predict.py
```

Conseils pour de meilleurs résultats :

- écris gros au marqueur noir ;
- utilise une feuille blanche ;
- évite les ombres ;
- garde le chiffre bien au centre du carré ;
- collecte au moins 30 à 50 images par chiffre avec la webcam.
