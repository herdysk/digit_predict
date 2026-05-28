# Consignes pour les étudiants

## Sujet

Vous devez créer un modèle d’intelligence artificielle capable de reconnaître les chiffres manuscrits de **0 à 9**.

Votre travail doit respecter les étapes suivantes :

1. Collecter des images de chiffres manuscrits.
2. Classer les images dans les dossiers correspondant aux chiffres.
3. Convertir les images en un fichier CSV.
4. Nettoyer les données avec Pandas.
5. Entraîner un modèle de Machine Learning.
6. Tester le modèle avec une nouvelle image.
7. Interpréter les résultats.

---

## Organisation des images

Chaque image doit être placée dans le dossier du chiffre correspondant.

Exemple :

```txt
Une image du chiffre 4 → dataset_images/4/
Une image du chiffre 9 → dataset_images/9/
```

---

## Travail attendu

À la fin, vous devez rendre :

- le fichier `digits_raw.csv` ;
- le fichier `digits_clean.csv` ;
- le modèle entraîné `digit_model.pkl` ;
- une capture ou une explication du score du modèle ;
- un test avec une image qui n’était pas dans l’entraînement.

---

## Questions à répondre

1. Pourquoi transforme-t-on une image en pixels ?
2. Pourquoi faut-il nettoyer les données ?
3. Quelle est la différence entre les données d’entraînement et les données de test ?
4. Que signifie l’accuracy ?
5. Pourquoi un modèle peut-il se tromper ?
6. Comment améliorer le modèle ?

---

## Barème proposé

| Critère | Points |
|---|---:|
| Collecte et classement des images | 4 |
| Création du CSV | 4 |
| Nettoyage avec Pandas | 4 |
| Entraînement du modèle | 4 |
| Test et interprétation | 4 |
| Total | 20 |
