from pathlib import Path
from typing import Literal

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

from model_pipeline import load_model, predict

MODEL_PATH = Path(__file__).parent / "classifier.joblib"

app = FastAPI(title="API de prédiction du churn")
model = load_model(str(MODEL_PATH))


class Client(BaseModel):
    CreditScore: int
    Gender: Literal["Female", "Male"]
    Age: int
    Tenure: int
    Balance: float
    NumOfProducts: int
    HasCrCard: Literal[0, 1]
    IsActiveMember: Literal[0, 1]
    EstimatedSalary: float


@app.post("/predict")
def predict_route(client: Client):
    try:
        prediction, probability = predict(model, client.model_dump())
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
    return {"prediction": prediction, "probabilite_churn": probability}
