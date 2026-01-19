import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, accuracy_score
from xgboost import XGBClassifier
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense
from tensorflow.keras.utils import to_categorical
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay

# Load CSV (use header row, trim spaces)
df = pd.read_csv("cubesat_dataset.csv", header=0, skipinitialspace=True)

# Ensure expected columns exist (and coerce numeric columns)
df.columns = [
    "Year", "Month", "Day",
    "Proton_density",
    "Solar_wind_speed",
    "IMF_magnitude",
    "Plasma_temperature"
]

# Coerce numeric columns and drop rows with invalid data
num_cols = ["Proton_density", "Solar_wind_speed", "IMF_magnitude", "Plasma_temperature"]
df[num_cols] = df[num_cols].apply(pd.to_numeric, errors="coerce")
df = df.dropna(subset=num_cols)

# Drop date (not useful for edge inference)
X = df[["Proton_density", "Solar_wind_speed", "IMF_magnitude", "Plasma_temperature"]]

# Since no IMF Bz, using multi-parameter thresholds (standard practice).
#Event loading

def label_event(row):
    if row["Solar_wind_speed"] > 700 or row["IMF_magnitude"] > 20:
        return 2   # Label -> Storm
    elif row["Solar_wind_speed"] > 500 or row["Proton_density"] > 10:
        return 1   # Label -> Disturbed
    else:
        return 0   # Label -> Quiet

y = X.apply(label_event, axis=1)

# Preprocessing

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y, test_size=0.2, random_state=42
)

# Random Forest -> Best for EDGE

rf = RandomForestClassifier(
    n_estimators=50,
    max_depth=5,
    random_state=42
)

rf.fit(X_train, y_train)

y_pred = rf.predict(X_test)

print("Random Forest Accuracy:", accuracy_score(y_test, y_pred))
print("Classification Report:", classification_report(y_test, y_pred))

# XGBoost -> Best Prediction Quality

xgb = XGBClassifier(
    n_estimators=100,
    max_depth=4,
    learning_rate=0.1,
    objective="multi:softmax",
    num_class=3
)

xgb.fit(X_train, y_train)

y_pred_xgb = xgb.predict(X_test)

print("XGBoost Accuracy:", accuracy_score(y_test, y_pred_xgb))

# Feed Forward Lightweight Neural Networks - FNNs

y_train_cat = to_categorical(y_train, 3)
y_test_cat = to_categorical(y_test, 3)

model = Sequential([
    Dense(32, activation="relu", input_shape=(4,)),
    Dense(16, activation="relu"),
    Dense(3, activation="softmax")
])

model.compile(
    optimizer="adam",
    loss="categorical_crossentropy",
    metrics=["accuracy"]
)

model.fit(X_train, y_train_cat, epochs=10, batch_size=16, verbose=1)

loss, acc = model.evaluate(X_test, y_test_cat)
print("FNN Accuracy:", acc)

# Real-Time Edge Inference Function
# edge_predict([6.2, 820, 25, 2_000_000])

def edge_predict(sample):
    sample_scaled = scaler.transform([sample])
    
    event = rf.predict(sample_scaled)[0]
    
    mapping = {0: "Quiet", 1: "Disturbed", 2: "Storm"}
    return mapping[event]
cm = confusion_matrix(y_test, y_pred)

# Random Forest - Confusion Matrix

disp = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=["Quiet", "Disturbed", "Storm"]
)

disp.plot(cmap="Blues")
plt.title("Confusion Matrix - Random Forest")
plt.show()

# Feature Importance Plot

importances = rf.feature_importances_
features = X.columns

plt.figure()
plt.bar(features, importances)
plt.title("Feature Importance - Random Forest")
plt.ylabel("Importance Score")
plt.xticks(rotation=15)
plt.show()

# Class Distribution Plot

y.value_counts().plot(kind="bar")
plt.title("Event Class Distribution")
plt.xlabel("Class")
plt.ylabel("Count")
plt.xticks([0,1,2], ["Quiet", "Disturbed", "Storm"], rotation=0)
plt.show()

# Prediction vs Actual 

plt.figure()
plt.scatter(range(len(y_test)), y_test, label="Actual", s=10)
plt.scatter(range(len(y_test)), y_pred_xgb, label="Predicted", s=10)
plt.legend()
plt.title("Actual vs Predicted Events")
plt.show()
