import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

file_path = r"C:\Users\HP\Downloads\bank-data\bank-data\bank-full.csv"

df = pd.read_csv(file_path, sep=';')

X = df.drop('y', axis=1)
y = df['y']

X = pd.get_dummies(X, drop_first=True)
y = y.map({'no': 0, 'yes': 1})

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

model = LogisticRegression(max_iter=2000)
model.fit(X_train, y_train)

print("Model trained successfully.")
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

y_pred = model.predict(X_test)

print("Accuracy:", accuracy_score(y_test, y_pred))
print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred))
print("\nClassification Report:")
print(classification_report(y_test, y_pred))
import joblib

joblib.dump(model, "logistic_regression_model.pkl")
print("Model saved successfully.")
