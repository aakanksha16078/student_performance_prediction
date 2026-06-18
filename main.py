import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, r2_score

import warnings
warnings.filterwarnings('ignore')

df = pd.read_csv("student_performance_dataset.csv")

print(df.head())
print(df.info())
print(df.shape)

df = pd.get_dummies(df, drop_first= True)
print(df.head())

X = df.drop(["student_id", "exam_score"], axis=1)
y = df["exam_score"]

print(X.shape)
print(y.shape) 

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)
print("Training:", X_train.shape)
print("Testing:", X_test.shape)

model = LinearRegression()
model.fit(X_train, y_train)
print("Model trained successfully!")

predictions = model.predict(X_test)
print(predictions[:10])

#evaluation
mae = mean_absolute_error(y_test, predictions)
r2 = r2_score(y_test, predictions)
print("MAE :",mae)
print("R2 SCORE :",r2)

#visualization
import matplotlib.pyplot as plt 

plt.scatter(y_test, predictions)
plt.xlabel("Actual Exam Scores")
plt.ylabel("Predicted Exam Scores")
plt.title("Student Performance Prediction")

plt.show()

#Predict a new student's score:
new_student = X.iloc[[0]]
predicted_score = model.predict(new_student)
print("Predicted Exam Score:", predicted_score[0])