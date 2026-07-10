import numpy as np
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import accuracy_score, classification_report
import joblib

RANDOM_STATE = 42
np.random.seed(RANDOM_STATE)

if __name__ == "__main__":
    print("Loading digits dataset...")
    digits = load_digits()
    X, y = digits.data, digits.target
    print(f"Samples: {X.shape[0]} | Features: {X.shape[1]} (8x8 images)")

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=RANDOM_STATE, stratify=y
    )

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    print("\nTraining Neural Network...")
    model = MLPClassifier(
        hidden_layer_sizes=(128, 64),
        max_iter=500,
        random_state=RANDOM_STATE
    )
    model.fit(X_train_scaled, y_train)

    y_pred = model.predict(X_test_scaled)
    acc = accuracy_score(y_test, y_pred)
    print(f"\nTest Accuracy: {acc:.4f}")
    print("\nClassification Report:\n", classification_report(y_test, y_pred))

    joblib.dump(model, "digit_model.pkl")
    joblib.dump(scaler, "scaler.pkl")
    print("\nModel and scaler saved!")