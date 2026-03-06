# Projet: Classification Sonar (Mine vs Roche)

Ce projet utilise le Machine Learning pour classifier des signaux sonar en deux classes:

- `R` = Roche
- `M` = Mine

Le modèle entraîné est une `RandomForestClassifier` de `scikit-learn`.

## 1. Installation de Python et création d'un environnement virtuel

### Prérequis

- Python 3.10+ (recommandé: 3.13)
- `pip`

### Vérifier Python

```bash
python --version
```

### Créer l'environnement virtuel

```bash
python -m venv env
```

### Activer l'environnement virtuel

```bash
source env/bin/activate
```

## 2. Installation des bibliothèques

Installer au minimum `pandas` et `scikit-learn`, puis les autres dépendances utilisées par le script:

```bash
pip install pandas scikit-learn numpy matplotlib seaborn joblib
```

## 3. Explication des fichiers de base

- `sonar.script.py`: script principal (chargement des données, préparation, visualisation, entraînement, évaluation, sauvegarde du modèle).
- `dataset/sonar.all-data.csv`: jeu de données sonar (208 lignes, 60 variables + 1 colonne cible).
- `output/modele_sonar.mod`: modèle entraîné sauvegardé avec `joblib`.
- `public/`: captures d'écran des résultats (terminal et visualisations).
- `command.txt`: rappel des commandes d'exécution.
- `README`: documentation du projet.

## 4. Utilisation (commande)

Depuis la racine du projet:

```bash
source env/bin/activate
python sonar.script.py
```

## 5. Résultat et capture d'écran

Exemple de sortie terminal observée:

```text
Précision du modèle : 80.95%
```

Interprétation:

- le modèle prédit correctement environ `81%` des exemples du jeu de test;
- c'est un bon résultat de base pour une première version;
- une amélioration est possible via optimisation d'hyperparamètres et validation croisée.

Captures d'écran du résultat (dossier `public/`):

![Résultat terminal](./public/terminal-resulta-precision.png)
_Sortie terminal avec la précision du modèle._

![Répartition des classes](./public/graph-repartition-des-min-et-des-roches.png)
_Visualisation de la distribution des classes Mine/Roche._

![Heatmap des corrélations](./public/heatmap-des-correlations-des-capteurs-sonnar.png)
_Matrice de corrélation des variables sonar._

## 6. Présentation de l'équipe projet

Projet réalisé par:

- `RAHARIMANANA Brayann 461-HTOL`
