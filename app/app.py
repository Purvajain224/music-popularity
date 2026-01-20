from fastapi import FastAPI
from pydantic import BaseModel
from predict import predict_popularity

app = FastAPI(title="Music Popularity Prediction API")

class MusicFeatures(BaseModel):
    Energy: float
    Valence: float
    Danceability: float
    Loudness: float
    Acousticness: float
    Tempo: float
    Speechiness: float
    Liveness: float

@app.post("/predict")
def predict(data: MusicFeatures):
    features = [
        data.Energy,
        data.Valence,
        data.Danceability,
        data.Loudness,
        data.Acousticness,
        data.Tempo,
        data.Speechiness,
        data.Liveness
    ]

    prediction = predict_popularity(features)
    return {"Predicted Popularity": prediction}

@app.get("/")
def home():
    return {"message": "Music Popularity Prediction API is running"}
