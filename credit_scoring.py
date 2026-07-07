import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression


data = pd.read_csv("credit_data.csv")


X = data[["Age", "Income", "LoanAmount", "CreditHistory"]]
y = data["CreditScore"]


X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)


model = LogisticRegression(max_iter=1000)
model.fit(X_train, y_train)


accuracy = model.score(X_test, y_test)
print("\nModel Accuracy:", round(accuracy * 100, 2), "%")


print("\nCREDIT SCORING SYSTEM ")

age = int(input("Enter Age: "))
income = int(input("Enter Annual Income: "))
loan = int(input("Enter Loan Amount: "))
history = int(input("Credit History (1 = Good, 0 = Bad): "))

user_data = pd.DataFrame({
    "Age": [age],
    "Income": [income],
    "Loan Amount": [loan],
    "Credit History": [history]
})

result = model.predict(user_data)
print("\n RESULT ")
if result[0] == 1:
    print("Credit Status : GOOD")
    print("Loan Approval Chance : HIGH")
else:
    print("Credit Status : BAD")
    print("Loan Approval Chance : LOW")