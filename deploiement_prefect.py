"""Deploiement Prefect - Churn Modelling (Etape 05).

Enregistre les flows aupres du serveur Prefect et lance un "worker" local
qui les execute (manuellement ou selon le planning).

Usage (apres `prefect server start` dans un autre terminal) :
    prefect config set PREFECT_API_URL="http://127.0.0.1:4200/api"
    python deploiement_prefect.py
"""

from prefect import serve
from prefect.schedules import Cron

from pipeline_prefect import (
    flow_all,
    flow_clean,
    flow_code,
    flow_evaluate,
    flow_install,
    flow_train,
)

TIMEZONE = "Africa/Tunis"

if __name__ == "__main__":
    deployments = [
        # Planifie : pipeline complet tous les jours a 02:00
        flow_all.to_deployment(
            name="ml-pipeline-all",
            schedule=Cron("0 2 * * *", timezone=TIMEZONE),
            tags=["full-pipeline", "mlops"],
        ),
        # Planifie : nettoyage tous les jours a 03:00
        flow_clean.to_deployment(
            name="ml-pipeline-clean",
            schedule=Cron("0 3 * * *", timezone=TIMEZONE),
            tags=["maintenance", "mlops"],
        ),
        # Lancement manuel uniquement (pas de schedule)
        flow_train.to_deployment(
            name="ml-pipeline-train",
            tags=["training", "mlops"],
        ),
        flow_evaluate.to_deployment(
            name="ml-pipeline-evaluate",
            tags=["evaluation", "mlops"],
        ),
        flow_code.to_deployment(
            name="ml-pipeline-code",
            tags=["quality", "mlops"],
        ),
        flow_install.to_deployment(
            name="ml-pipeline-install",
            tags=["setup", "mlops"],
        ),
    ]

    # Bloque le terminal : le worker attend et execute les flows
    serve(*deployments)
