# Deep Learning: small neural network for student pass/fail classification.
# passed: 1 = Pass, 0 = Not pass
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, classification_report
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense

data = pd.read_csv("student_pass.csv")
X = data[["study_hours", "attendance"]]
y = data["passed"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, random_state=42, stratify=y
)

scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

model = Sequential([
    Dense(8, activation="relu", input_shape=(2,)),
    Dense(4, activation="relu"),
    Dense(1, activation="sigmoid")
])
model.compile(optimizer="adam", loss="binary_crossentropy", metrics=["accuracy"])
model.fit(X_train, y_train, epochs=100, batch_size=4, verbose=0)

probabilities = model.predict(X_test, verbose=0).ravel()
predictions = (probabilities >= 0.5).astype(int)
print("Test accuracy:", round(accuracy_score(y_test, predictions), 2))
print(classification_report(y_test, predictions, zero_division=0))

hours = float(input("Enter study hours: "))
attendance = float(input("Enter attendance percentage: "))
new_student = pd.DataFrame({"study_hours": [hours], "attendance": [attendance]})
new_student = scaler.transform(new_student)
probability = model.predict(new_student, verbose=0)[0][0]
print(f"Estimated pass probability: {probability:.1%}")
print("Prediction:", "PASS" if probability >= 0.5 else "NOT PASS")
