# Machine Learning: predict marks from study hours using Linear Regression.
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, r2_score

data = pd.read_csv("student_marks.csv")
X = data[["study_hours"]]
y = data["marks"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

model = LinearRegression()
model.fit(X_train, y_train)

predictions = model.predict(X_test)
print("Actual:", list(y_test))
print("Predicted:", [round(x, 1) for x in predictions])
print("MAE:", round(mean_absolute_error(y_test, predictions), 2))
print("R2:", round(r2_score(y_test, predictions), 2))

hours = float(input("Enter study hours for prediction: "))
new_data = pd.DataFrame({"study_hours": [hours]})
print("Predicted marks:", round(model.predict(new_data)[0], 2))
