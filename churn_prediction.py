import pandas as pd
import numpy as np
import tkinter as tk
from tkinter import messagebox
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.linear_model import LogisticRegression

# =========================
# LOAD DATA
# =========================
df = pd.read_csv("telecom_churn.csv")

# Clean TotalCharges
df['TotalCharges'] = pd.to_numeric(df['TotalCharges'], errors='coerce')
df.dropna(inplace=True)

# Encode categorical columns
le = LabelEncoder()
for col in df.select_dtypes(include=['object', 'string']).columns:
    df[col] = le.fit_transform(df[col])

# Features and Target
X = df.drop('Churn', axis=1)
y = df['Churn']

# Scaling
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# Train model
X_train, X_test, y_train, y_test = train_test_split(X_scaled, y, test_size=0.2)

model = LogisticRegression(max_iter=1000)
model.fit(X_train, y_train)

# =========================
# PREDICTION FUNCTION
# =========================
def predict():
    try:
        tenure = float(entry_tenure.get())
        monthly = float(entry_monthly.get())
        total = float(entry_total.get())

        contract = contract_var.get()
        internet = internet_var.get()

        contract_map = {"Month-to-month":0, "One year":1, "Two year":2}
        internet_map = {"DSL":0, "Fiber optic":1, "No":2}

        input_dict = {
            'tenure': tenure,
            'MonthlyCharges': monthly,
            'TotalCharges': total,
            'Contract': contract_map[contract],
            'InternetService': internet_map[internet]
        }

        input_df = pd.DataFrame([input_dict])

        # Add missing columns
        for col in X.columns:
            if col not in input_df.columns:
                input_df[col] = 0

        # Match column order
        input_df = input_df[X.columns]

        # Scale
        input_scaled = scaler.transform(input_df)

        prediction = model.predict(input_scaled)[0]
        prob = model.predict_proba(input_scaled)[0][1]

        if prediction == 1:
            result_label.config(
                text=f"High Churn Risk 🚨\nProbability: {prob:.2f}",
                fg="red"
            )
        else:
            result_label.config(
                text=f"Customer Safe ✅\nProbability: {prob:.2f}",
                fg="green"
            )

    except Exception as e:
        messagebox.showerror("Error", f"Invalid Input\n{e}")

# =========================
# ANALYTICS FUNCTIONS
# =========================
def show_analytics():
    # Churn Distribution
    sns.countplot(x='Churn', data=df)
    plt.title("Churn Distribution")
    plt.show()

    # Monthly Charges Distribution
    df['MonthlyCharges'].hist()
    plt.title("Monthly Charges Distribution")
    plt.show()

    # Tenure vs Churn
    sns.boxplot(x='Churn', y='tenure', data=df)
    plt.title("Tenure vs Churn")
    plt.show()

    # Monthly Charges vs Churn
    sns.boxplot(x='Churn', y='MonthlyCharges', data=df)
    plt.title("Monthly Charges vs Churn")
    plt.show()

def show_correlation():
    plt.figure(figsize=(10,8))
    sns.heatmap(df.corr(), cmap='coolwarm')
    plt.title("Correlation Matrix")
    plt.show()

# =========================
# GUI DESIGN
# =========================
root = tk.Tk()
root.title("Customer Churn Prediction System")
root.geometry("430x550")

tk.Label(root, text="Customer Churn Prediction System",
         font=("Arial", 16, "bold")).pack(pady=10)

tk.Label(root, text="Tenure").pack()
entry_tenure = tk.Entry(root)
entry_tenure.pack()

tk.Label(root, text="Monthly Charges").pack()
entry_monthly = tk.Entry(root)
entry_monthly.pack()

tk.Label(root, text="Total Charges").pack()
entry_total = tk.Entry(root)
entry_total.pack()

# Dropdowns
contract_var = tk.StringVar(value="Month-to-month")
tk.Label(root, text="Contract Type").pack()
tk.OptionMenu(root, contract_var,
              "Month-to-month", "One year", "Two year").pack()

internet_var = tk.StringVar(value="DSL")
tk.Label(root, text="Internet Service").pack()
tk.OptionMenu(root, internet_var,
              "DSL", "Fiber optic", "No").pack()

# Buttons
tk.Button(root, text="Predict",
          command=predict, bg="blue", fg="white").pack(pady=10)

tk.Button(root, text="Show Analytics",
          command=show_analytics).pack(pady=5)

tk.Button(root, text="Show Correlation",
          command=show_correlation).pack(pady=5)

# Result
result_label = tk.Label(root, text="",
                        font=("Arial", 12, "bold"))
result_label.pack(pady=20)

root.mainloop()
