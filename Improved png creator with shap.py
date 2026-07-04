import pandas as pd
import tkinter as tk
from tkinter import messagebox
import os
import joblib
from tensorflow.keras.models import load_model
import matplotlib.pyplot as plt
import numpy as np
import shap

# --- PATHS ---
desktop_path = r"C:\Users\Darsh\OneDrive\Desktop"
model_path = os.path.join(desktop_path, "heart_model.h5")
scaler_path = os.path.join(desktop_path, "scaler.pkl")

# --- GLOBALS ---
model = None
scaler = None
explainer = None

# --- COLUMN NAMES ---
model_columns = [
    "age", "gender", "height", "weight",
    "ap_hi", "ap_lo", "cholesterol",
    "gluc", "smoke", "alco", "active"
]

display_columns = [
    "Age", "Gender", "Height", "Weight",
    "Sys BP", "Dia BP", "Cholesterol",
    "Glucose", "Smoke", "Alcohol", "Active"
]

# --- LOAD MODELS ---
def load_assets():
    global model, scaler
    try:
        if os.path.exists(model_path):
            model = load_model(model_path)
            print("Heart Model loaded.")

        if os.path.exists(scaler_path):
            scaler = joblib.load(scaler_path)
            print("Scaler loaded.")

    except Exception as e:
        print(f"Error: {e}")

# --- INIT SHAP ---
def init_explainer():
    global explainer
    if model is not None:
        background = np.zeros((10, 11))
        explainer = shap.Explainer(model, background)
        print("SHAP Explainer Ready")

load_assets()
init_explainer()

# --- DOCTOR STYLE XAI ---
def show_doctor_xai(scaled_input, feature_names, raw_values):
    try:
        shap_values = explainer(scaled_input)
        values = shap_values.values[0]

        feature_impact = list(zip(feature_names, values, raw_values))
        feature_impact.sort(key=lambda x: abs(x[1]), reverse=True)

        # -------- GRAPH --------
        names = [f[0] for f in feature_impact]
        vals = [f[1] for f in feature_impact]
        colors = ['red' if v > 0 else 'green' for v in vals]

        plt.figure(figsize=(8, 5))
        plt.barh(names, vals, color=colors)
        plt.xlabel("Impact on Risk")
        plt.title("Clinical AI Explanation")
        plt.gca().invert_yaxis()
        plt.tight_layout()
        plt.show()

        # -------- TERMINAL TABLE --------
        print("\n🧠 AI MEDICAL TABLE")
        print("="*60)
        print(f"{'Feature':<15}{'Value':<10}{'Impact':<10}{'Effect'}")
        print("-"*60)

        for name, val, actual in feature_impact:
            effect = "↑ Risk" if val > 0 else "↓ Risk"
            print(f"{name:<15}{actual:<10}{val:+.3f}     {effect}")

        print("="*60)

        # -------- TOP 3 --------
        risk_features = [f for f in feature_impact if f[1] > 0]
        risk_features.sort(key=lambda x: x[1], reverse=True)
        top3 = risk_features[:3]

        print("\n🏥 TOP 3 RISK FACTORS")
        print("="*40)

        if not top3:
            print("No major risk factors.")
        else:
            for name, val, actual in top3:
                print(f"{name} ({actual}) → INCREASES RISK (+{val:.3f})")

        print("="*40)

    except Exception as e:
        print("XAI Error:", e)

# --- RESET ---
def reset_fields():
    for entry in entries:
        entry.delete(0, tk.END)
        entry.insert(0, "0")
    result_label.config(text="READY")
    explanation_label.config(text="Waiting for analysis...")

# --- ANALYSIS ---
def analyze_patient():
    if model is None or scaler is None:
        messagebox.showerror("Error", "Model or scaler missing")
        return

    try:
        raw_vals = [float(e.get()) for e in entries]

        # ✅ USE MODEL COLUMNS (FIXED)
        df = pd.DataFrame([raw_vals], columns=model_columns)

        scaled = scaler.transform(df)
        prob = float(model.predict(scaled, verbose=0)[0][0])

        # --- RESULT TEXT ---
        if prob < 0.35:
            res = f"LOW RISK ({prob:.2f})"
            col = "green"
        elif prob < 0.65:
            res = f"MODERATE ({prob:.2f})"
            col = "orange"
        else:
            res = f"HIGH RISK ({prob:.2f})"
            col = "red"

        result_label.config(text=res, fg=col)

        # ✅ FIXED CALL
        show_doctor_xai(scaled, display_columns, raw_vals)

    except Exception as e:
        messagebox.showerror("Error", str(e))

# --- UI ---
root = tk.Tk()
root.title("Heart AI Pro - Clinical XAI")
root.geometry("550x800")

entries = []
for f in display_columns:
    frame = tk.Frame(root)
    frame.pack()
    tk.Label(frame, text=f, width=20).pack(side="left")
    e = tk.Entry(frame)
    e.insert(0, "0")
    e.pack(side="right")
    entries.append(e)

# Buttons
tk.Button(root, text="ANALYZE", command=analyze_patient, bg="blue", fg="white").pack(pady=10)
tk.Button(root, text="RESET", command=reset_fields).pack()

result_label = tk.Label(root, text="READY", font=("Arial", 16, "bold"))
result_label.pack(pady=20)

root.mainloop()