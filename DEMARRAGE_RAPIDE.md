# Démarrage rapide

Ce projet contient maintenant un petit dataset d'exemple dans `dataset_images/`.

Sur Mac, utilise `python3` au lieu de `python`.

```bash
python3 -m pip install -r requirements.txt
python3 create_csv.py
python3 clean_data.py
python3 train_model.py
python3 webcam_predict.py
```

Pourquoi ton erreur est arrivée : les dossiers `dataset_images/0` à `dataset_images/9` étaient vides, donc `create_csv.py` a créé un CSV avec 0 image. Sans données, `train_model.py` ne peut pas créer `models/digit_model.pkl`.

Pour collecter tes propres images avec la webcam :

```bash
python3 collect_digits_webcam.py
```

Puis refais :

```bash
python3 create_csv.py
python3 clean_data.py
python3 train_model.py
python3 webcam_predict.py
```
