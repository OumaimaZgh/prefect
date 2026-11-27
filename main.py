"""
main.py : exécute les étapes du pipeline via des arguments CLI.

Exemples :
    python main.py --train
    python main.py --evaluate
    python main.py --train --evaluate
    python main.py --predict
"""

import argparse

from model_pipeline import (
    evaluate_model,
    load_model,
    prepare_data,
    save_model,
    train_model,
)


def parse_args():
    p = argparse.ArgumentParser(description="Pipeline ML - Churn Modelling")
    p.add_argument("--data", default="Churn_Modelling.csv", help="chemin du CSV")
    p.add_argument("--model", default="classifier.joblib", help="chemin du modèle")
    p.add_argument("--train", action="store_true", help="entraîner et sauvegarder")
    p.add_argument(
        "--evaluate", action="store_true", help="évaluer le modèle sauvegardé"
    )
    p.add_argument("--predict", action="store_true", help="exemple de prédiction")
    return p.parse_args()


def main():
    args = parse_args()
    if not (args.train or args.evaluate or args.predict):
        print("Aucune action demandée. Utilisez --train, --evaluate ou --predict.")
        return

    x_train, x_test, y_train, y_test = prepare_data(args.data)

    if args.train:
        model = train_model(x_train, y_train)
        save_model(model, args.model)

    if args.evaluate:
        evaluate_model(load_model(args.model), x_test, y_test)

    if args.predict:
        model = load_model(args.model)
        # Même exemple que le notebook, avec les noms de colonnes
        sample = x_test.iloc[[0]].copy()
        sample.iloc[0] = [850, 0, 43, 2, 125510.82, 1, 1, 1, 79084.10]
        pred = model.predict(sample)[0]
        print(
            "[predict] Client",
            "quitte la banque (Exited=1)" if pred else "reste (Exited=0)",
        )


if __name__ == "__main__":
    main()
