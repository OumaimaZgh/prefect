"""
model_pipeline.py
-----------------
Pipeline ML modulaire pour la prédiction du churn bancaire.

Fonctions :
- prepare_data() : charger, nettoyer et préparer les données.
- train_model() : entraîner un Random Forest.
- evaluate_model() : évaluer le modèle.
- save_model() : sauvegarder le modèle.
- load_model() : charger un modèle sauvegardé.
"""

import os
import joblib
import pandas as pd

from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder

# Colonne cible à prédire
TARGET = "Exited"

# Colonnes inutiles pour la prédiction
COLUMNS_TO_DROP = ["RowNumber", "CustomerId", "Surname", "Geography"]


# =====================================================
# 1. PREPARATION DES DONNEES
# =====================================================


def prepare_data(csv_path, test_size=0.2, random_state=1):
    """
    Charge le CSV, nettoie les données et crée les ensembles
    d'entraînement et de test.
    """

    # Vérifier si le fichier CSV existe
    if not os.path.isfile(csv_path):
        raise FileNotFoundError(f"Fichier introuvable : {csv_path}")

    # Lire le dataset
    df = pd.read_csv(csv_path)

    # Vérifier la présence de la colonne cible
    if TARGET not in df.columns:
        raise ValueError(f"Colonne cible '{TARGET}' absente du fichier.")

    # Vérifier les valeurs manquantes
    n_missing = int(df.isna().sum().sum())

    if n_missing:
        print(f"[prepare_data] {n_missing} valeurs manquantes -> lignes supprimées")
        df = df.dropna()

    # Supprimer les lignes dupliquées
    df = df.drop_duplicates()

    # Encoder la variable Gender :
    # Transformer les valeurs textuelles en valeurs numériques
    df["Gender"] = LabelEncoder().fit_transform(df["Gender"])

    # Supprimer les colonnes inutiles
    df = df.drop(columns=COLUMNS_TO_DROP, errors="ignore")

    # Séparer les variables explicatives (X)
    # et la variable cible (Y)
    x = df.drop(columns=[TARGET])
    y = df[TARGET]

    # Diviser les données en entraînement et test
    x_train, x_test, y_train, y_test = train_test_split(
        x, y, test_size=test_size, random_state=random_state
    )

    print(f"[prepare_data] train={x_train.shape}, test={x_test.shape}")

    return x_train, x_test, y_train, y_test


# =====================================================
# 2. ENTRAINEMENT DU MODELE
# =====================================================


def train_model(x_train, y_train, n_estimators=100, random_state=42):
    """
    Entraîne un modèle Random Forest.
    """

    # Créer le classificateur Random Forest
    model = RandomForestClassifier(n_estimators=n_estimators, random_state=random_state)

    # Entraîner le modèle avec les données d'entraînement
    model.fit(x_train, y_train)

    print("[train_model] modèle entraîné")

    return model


# =====================================================
# 3. EVALUATION DU MODELE
# =====================================================


def evaluate_model(model, x_test, y_test):
    """
    Évalue le modèle sur les données de test.
    """

    # Effectuer les prédictions
    y_pred = model.predict(x_test)

    # Calculer les métriques d'évaluation
    results = {
        "accuracy": accuracy_score(y_test, y_pred),
        "confusion_matrix": confusion_matrix(y_test, y_pred),
        "report": classification_report(y_test, y_pred),
    }

    # Afficher l'accuracy
    print(f"[evaluate_model] Accuracy : {results['accuracy'] * 100:.2f} %")

    # Afficher la matrice de confusion
    print("Matrice de confusion :\n", results["confusion_matrix"])

    # Afficher le rapport de classification
    print(results["report"])

    return results


# =====================================================
# 4. SAUVEGARDE DU MODELE
# =====================================================


def save_model(model, path="classifier.joblib"):
    """
    Sauvegarde le modèle entraîné avec joblib.
    """

    joblib.dump(model, path)

    print(f"[save_model] modèle sauvegardé : {path}")


# =====================================================
# 5. CHARGEMENT DU MODELE
# =====================================================


def load_model(path="classifier.joblib"):
    """
    Charge un modèle déjà sauvegardé.
    """

    # Vérifier si le modèle existe
    if not os.path.isfile(path):
        raise FileNotFoundError(f"Modèle introuvable : {path} (lancez d'abord --train)")

    # Charger le modèle
    model = joblib.load(path)

    print(f"[load_model] modèle chargé : {path}")

    return model


# =====================================================
# 6. PREDICTION
# =====================================================


def predict(model, data):
    """
    Prédit le churn d'un client (dictionnaire de caractéristiques).
    """
    row = dict(data)

    # Même encodage qu'à l'entraînement (LabelEncoder : ordre alphabétique)
    row["Gender"] = {"Female": 0, "Male": 1}[row["Gender"]]

    # Mêmes colonnes, dans le même ordre qu'à l'entraînement
    x = pd.DataFrame([row])[list(model.feature_names_in_)]

    prediction = int(model.predict(x)[0])
    probability = float(model.predict_proba(x)[0][1])

    return prediction, probability
