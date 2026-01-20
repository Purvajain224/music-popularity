import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import r2_score

# Load dataset
df = pd.read_csv("m_data/Spotify_data.csv")
df.drop(columns=["Unnamed: 0"], inplace=True)

# Feature selection
features = [
    'Energy',
    'Valence',
    'Danceability',
    'Loudness',
    'Acousticness',
    'Tempo',
    'Speechiness',
    'Liveness'
]

X = df[features]
y = df['Popularity']

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Scaling
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# Train model
model = RandomForestRegressor(
    n_estimators=100,
    random_state=42
)
model.fit(X_train_scaled, y_train)

# Predictions
y_pred = model.predict(X_test_scaled)

# Evaluation
score = r2_score(y_test, y_pred)
print("R2 Score:", score)

import joblib

# Save model and scaler
joblib.dump(model, "model/music_popularity_model.pkl")
joblib.dump(scaler, "model/scaler.pkl")

print("Model and scaler saved successfully!")
