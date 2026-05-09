import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report
import joblib

# Load dataset
data = pd.read_csv('gesture_data.csv')

X = data.drop('label', axis=1).values
y = data['label'].values

# Hand feature index ranges (126 features total: 63 per hand)
right_hand_idx = slice(0, 63)
left_hand_idx = slice(63, 126)

def is_hand_present(features, idx):
    return not np.all(features[idx] == 0)

# Split into one-hand and two-hand samples
one_hand_rows = []
two_hands_rows = []

for i, features in enumerate(X):
    right = is_hand_present(features, right_hand_idx)
    left = is_hand_present(features, left_hand_idx)
    if right and left:
        two_hands_rows.append(i)
    elif right or left:
        one_hand_rows.append(i)

X_one = X[one_hand_rows]
y_one = y[one_hand_rows]

X_two = X[two_hands_rows]
y_two = y[two_hands_rows]

# --- One-hand model ---
le_one = LabelEncoder()
y_one_enc = le_one.fit_transform(y_one)

scaler_one = StandardScaler()
X_one_scaled = scaler_one.fit_transform(X_one)

X1_train, X1_test, y1_train, y1_test = train_test_split(X_one_scaled, y_one_enc, test_size=0.2, random_state=42)
model_one = RandomForestClassifier(n_estimators=100, random_state=42)
model_one.fit(X1_train, y1_train)

y1_pred = model_one.predict(X1_test)
print("=" * 50)
print("ONE-HAND MODEL")
print("=" * 50)
print(classification_report(y1_test, y1_pred, target_names=le_one.classes_))
print(f"Accuracy: {model_one.score(X1_test, y1_test):.4f}")

# --- Two-hand model ---
le_two = LabelEncoder()
y_two_enc = le_two.fit_transform(y_two)

scaler_two = StandardScaler()
X_two_scaled = scaler_two.fit_transform(X_two)

X2_train, X2_test, y2_train, y2_test = train_test_split(X_two_scaled, y_two_enc, test_size=0.2, random_state=42)
model_two = RandomForestClassifier(n_estimators=100, random_state=42)
model_two.fit(X2_train, y2_train)

y2_pred = model_two.predict(X2_test)
print("=" * 50)
print("TWO-HAND MODEL")
print("=" * 50)
print(classification_report(y2_test, y2_pred, target_names=le_two.classes_))
print(f"Accuracy: {model_two.score(X2_test, y2_test):.4f}")

# Save models
joblib.dump(model_one, 'gesture_model_one_hand.pkl')
joblib.dump(scaler_one, 'scaler_one_hand.pkl')
joblib.dump(le_one, 'label_encoder_one_hand.pkl')

joblib.dump(model_two, 'gesture_model_two_hands.pkl')
joblib.dump(scaler_two, 'scaler_two_hands.pkl')
joblib.dump(le_two, 'label_encoder_two_hands.pkl')

print("\n✅ Both models trained and saved successfully!")
