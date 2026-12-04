
"""Tests unitaires du projet Churn."""

from main import prepare_data


def test_prepare_data_retourne_4_elements():
    resultat = prepare_data("Churn_Modelling.csv")
    assert len(resultat) == 4


def test_train_test_non_vides():
    x_train, x_test, y_train, y_test = prepare_data("Churn_Modelling.csv")
    assert len(x_train) > 0 and len(x_test) > 0
    assert len(x_train) == len(y_train)
