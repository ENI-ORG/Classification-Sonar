import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, confusion_matrix

# ==========================================
# Étape 1 : Définir le problème à résoudre
# ==========================================
# L'objectif est de discriminer les signaux sonar renvoyés par un cylindre 
# métallique (mine) de ceux renvoyés par une roche [3].

# ==========================================
# Étape 2 : Acquérir les données
# ==========================================
# Le fichier sonar.all-data contient 208 observations avec 60 caractéristiques [4, 5].
dataset = pd.read_csv("./dataset/sonar.all-data.csv", header=None)

# ==========================================
# Étape 3 : Préparation des données
# ==========================================
# Transformation des labels 'R' (Roche) et 'M' (Mine) en valeurs numériques.
dataset[60] = dataset[60].map({'R': 0, 'M': 1})

# Séparation des features (X) et de la cible (y)
X = dataset.iloc[:, 0:60].values
y = dataset.iloc[:, 60].values

# ==========================================
# Étape 4 : Observation des données
# ==========================================
print("--- Structure du dataset ---")
print(dataset.shape)

print("\n--- Informations générales ---")
print(dataset.info())

print("\n--- Statistiques descriptives ---")
print(dataset.describe())

# ==========================================
# Étape 5 : Analyse et Corrélation
# ==========================================
# Visualisation de la répartition des classes (Mine vs Roche)
plt.figure(figsize=(8, 6))
sns.countplot(x=dataset[60])
plt.title("Répartition des Mines (1) et des Roches (0)")
plt.show()

# Calcul de corrélation (pour voir quelles fréquences impactent le plus la détection)
# Similaire à la heatmap du code source [12].
plt.figure(figsize=(12, 10))
corr = dataset.corr()
sns.heatmap(corr, cmap='coolwarm')
plt.title("Heatmap des corrélations des 60 capteurs sonar")
plt.show()

# ==========================================
# Étape 6 : Entraînement (Train) et Évaluation
# ==========================================
# Division en jeu d'apprentissage (80%) et validation (20%) [13].
X_TRAIN, X_TEST, Y_TRAIN, Y_TEST = train_test_split(X, y, test_size=0.2, random_state=42)

# Utilisation de la Forêt Aléatoire (Random Forest), algorithme performant 
# cité dans les sources pour la catégorisation [14, 15].
algorithme = RandomForestClassifier(n_estimators=100)
algorithme.fit(X_TRAIN, Y_TRAIN)

# Prédictions et score
predictions = algorithme.predict(X_TEST)
precision = accuracy_score(Y_TEST, predictions)

print(f"\nPrécision du modèle : {precision * 100:.2f}%")

# Sauvegarde du modèle pour le Pipeline IA (Model.pkl)
import joblib
joblib.dump(algorithme, './output/modele_sonar.mod')
