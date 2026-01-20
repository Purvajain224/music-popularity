import joblib
import numpy as np
import warnings

warnings.filterwarnings("ignore")

model = joblib.load("model/music_popularity_model.pkl")
scaler = joblib.load("model/scaler.pkl")

def predict_popularity(features):
    features = np.array(features).reshape(1, -1)
    features_scaled = scaler.transform(features)
    prediction = model.predict(features_scaled)
    return int(prediction[0])
