import pandas as pd
from pathlib import Path


from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

import joblib
import numpy as np


BASE_DIR = Path(__file__).resolve().parent

file_path = BASE_DIR / "data" / "StudentPerformanceFactors.csv"

print("File location:", file_path)
print("File exists:", file_path.exists())


# Load dataset
df = pd.read_csv(file_path)

#Display First 5 Recods
print(df.head())

# Dataset rows and columns
print("Dataset Shape:", df.shape)

# Dataset infromation
print(df.info())

# Check missing values
print(df.isnull().sum())



# Select input features
X = df[
    [
        "Attendance",
        "Hours_Studied",
        "Previous_Scores"
    ]
]

# Select target
y = df["Exam_Score"]

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

print("Training records:", len(X_train))
print("Testing records:", len(X_test))

# Create Model
model = RandomForestRegressor(
    n_estimators=200,
    random_state=42
)

# Train Model
model.fit(X_train, y_train)

print("Model training completed")

# Prediction
y_pred = model.predict(X_test)

# Model evaluation
mae = mean_absolute_error(y_test, y_pred)

mse = mean_squared_error(y_test, y_pred)

rmse = np.sqrt(mse)

r2 = r2_score(y_test, y_pred)

print("MAE:", mae)
print("MSE:", mse)
print("RMSE:", rmse)
print("R2 Score:", r2)

# Save trained model
joblib.dump(model, BASE_DIR / "student_model.pkl")

# Test model with new student data

new_student = pd.DataFrame({
    "Attendance": [85],
    "Hours_Studied": [5],
    "Previous_Scores": [70]
})

prediction = model.predict(new_student)

print("Predicted Exam Score:", prediction[0])

print("Model save successfully!")

