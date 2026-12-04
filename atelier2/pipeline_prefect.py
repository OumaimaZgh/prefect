"""Pipeline Prefect - Churn Modelling."""

import argparse
import subprocess
import sys

from prefect import flow, task
from prefect.cache_policies import NO_CACHE

# Fonctions utilisées par main.py (définies dans model_pipeline.py)
from main import (
    evaluate_model,
    load_model,
    prepare_data,
    save_model,
    train_model,
)

DATA_PATH = "Churn_Modelling.csv"
MODEL_PATH = "classifier.joblib"


# ---------------- TASKS ----------------

@task(name="Installer les dependances", cache_policy=NO_CACHE, log_prints=True)
def installer_dependances():
    subprocess.run(
        [sys.executable, "-m", "pip", "install", "-r", "requirements.txt"],
        check=True,
    )


@task(name="Preparation des donnees", cache_policy=NO_CACHE, log_prints=True)
def preparer_donnees(data_path):
    return prepare_data(data_path)


@task(name="Entrainement du modele", cache_policy=NO_CACHE, log_prints=True)
def entrainer_modele(x_train, y_train):
    return train_model(x_train, y_train)


@task(name="Sauvegarder le modele", cache_policy=NO_CACHE, log_prints=True)
def sauvegarder_modele(model, model_path):
    save_model(model, model_path)


@task(name="Charger le modele", cache_policy=NO_CACHE, log_prints=True)
def charger_modele(model_path):
    return load_model(model_path)


@task(name="Evaluer le modele", cache_policy=NO_CACHE, log_prints=True)
def evaluer_modele(model, x_test, y_test):
    return evaluate_model(model, x_test, y_test)["accuracy"]


# ---------------- FLOWS ----------------

@flow(name="all")
def flow_all(data_path: str = DATA_PATH, model_path: str = MODEL_PATH):
    installer_dependances()
    x_train, x_test, y_train, y_test = preparer_donnees(data_path)
    model = entrainer_modele(x_train, y_train)
    sauvegarder_modele(model, model_path)
    evaluer_modele(model, x_test, y_test)


@flow(name="train")
def flow_train(data_path: str = DATA_PATH, model_path: str = MODEL_PATH):
    x_train, _, y_train, _ = preparer_donnees(data_path)
    model = entrainer_modele(x_train, y_train)
    sauvegarder_modele(model, model_path)


@flow(name="evaluate")
def flow_evaluate(data_path: str = DATA_PATH, model_path: str = MODEL_PATH):
    _, x_test, _, y_test = preparer_donnees(data_path)
    model = charger_modele(model_path)
    evaluer_modele(model, x_test, y_test)


# ---------------- SCRIPT ----------------

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--flow",
        choices=["all", "train", "entrainement", "evaluate"],
        default="all",
    )
    args = parser.parse_args()

    flows = {
        "all": flow_all,
        "train": flow_train,
        "entrainement": flow_train,
        "evaluate": flow_evaluate,
    }
    flows[args.flow]()
