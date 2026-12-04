"""Pipeline Prefect - Churn Modelling."""

import argparse
import shutil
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

# Seuls fichiers analysés par les étapes de qualité et de sécurité
FICHIERS = ["model_pipeline.py", "main.py", "pipeline_prefect.py", "app.py"]


# ---------------- TASKS ----------------


@task(name="Installer les dependances", cache_policy=NO_CACHE, log_prints=True)
def installer_dependances():
    subprocess.run(
        [sys.executable, "-m", "pip", "install", "-r", "requirements.txt"],
        check=True,
    )


@task(name="Nettoyer le projet", cache_policy=NO_CACHE, log_prints=True)
def nettoyer_projet():
    for dossier in ["__pycache__", ".pytest_cache"]:
        shutil.rmtree(dossier, ignore_errors=True)
        print(f"Supprime : {dossier}")


@task(name="Formatage du code", cache_policy=NO_CACHE, log_prints=True)
def formater_code():
    subprocess.run([sys.executable, "-m", "black", *FICHIERS], check=True)


@task(name="Qualite du code", cache_policy=NO_CACHE, log_prints=True)
def verifier_qualite():
    subprocess.run(
        [sys.executable, "-m", "flake8", "--max-line-length=88", *FICHIERS],
        check=True,
    )


@task(name="Securite du code", cache_policy=NO_CACHE, log_prints=True)
def verifier_securite():
    # -ll : ignore les alertes de severite basse (ex. usage de subprocess)
    subprocess.run([sys.executable, "-m", "bandit", "-ll", *FICHIERS], check=True)


@task(name="Tests unitaires", cache_policy=NO_CACHE, log_prints=True)
def lancer_tests():
    subprocess.run(
        [sys.executable, "-m", "pytest", "-v", "test_pipeline.py"],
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


@task(name="Lancer l'API FastAPI", cache_policy=NO_CACHE, log_prints=True)
def lancer_api():
    commande = [
        sys.executable,
        "-m",
        "uvicorn",
        "app:app",
        "--reload",
        "--host",
        "0.0.0.0",  # nosec B104
        "--port",
        "8000",
    ]
    subprocess.run(commande, check=True)


# ---------------- FLOWS ----------------


@flow(name="install")
def flow_install():
    installer_dependances()


@flow(name="clean")
def flow_clean():
    nettoyer_projet()


@flow(name="code")
def flow_code():
    formater_code()
    verifier_qualite()
    verifier_securite()
    lancer_tests()


@flow(name="all")
def flow_all(data_path: str = DATA_PATH, model_path: str = MODEL_PATH):
    installer_dependances()
    formater_code()
    verifier_qualite()
    verifier_securite()
    lancer_tests()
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


@flow(name="api")
def flow_api():
    lancer_api()


# ---------------- SCRIPT ----------------

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--flow",
        choices=[
            "all",
            "train",
            "entrainement",
            "evaluate",
            "code",
            "install",
            "clean",
            "api",
        ],
        default="all",
    )
    args = parser.parse_args()

    flows = {
        "all": flow_all,
        "train": flow_train,
        "entrainement": flow_train,
        "evaluate": flow_evaluate,
        "code": flow_code,
        "install": flow_install,
        "clean": flow_clean,
        "api": flow_api,
    }
    flows[args.flow]()
