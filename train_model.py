import numpy as np
import os
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
import joblib

# Define gestures
gestures = [ 'hello', 'namaste']

# Load data
X, y = [], []
for label, gesture in enumerate(gestures):
    files = os.listdir(f'data/{gesture}')
    for file in files:
        filepath = f'data/{gesture}/{file}'
        landmarks = np.loadtxt(filepath)
        X.append(landmarks)
        y.append(label)

X = np.array(X)
y = np.array(y)

# Split data into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Train the model
model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X_train, y_train)

# Evaluate the model
y_pred = model.predict(X_test)
accuracy = accuracy_score(y_test, y_pred)
print(f"Model Accuracy: {accuracy * 100:.2f}%")

# Save the trained model
joblib.dump(model, 'gesture_model.pkl')
print("Model saved as 'gesture_model.pkl'")