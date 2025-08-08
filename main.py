from fastapi import FastAPI,HTTPException
from predict_diabetes import predict_diabetes_disease

app=FastAPI()

@app.post("/diabetes_pred")
def diabetes_predict(features: list[float]):
    try:
        risk=predict_diabetes_disease(features)
        return {"risk_score":risk}
    except Exception as e:
        raise HTTPException(status_code=500,detail=str(e))