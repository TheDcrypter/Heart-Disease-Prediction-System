import pandas as pd
import tkinter as tk
from tkinter import messagebox
import os
import joblib
from tensorflow.keras.models import load_model
import matplotlib.pyplot as plt
import numpy as np

# --- PATHS ---
desktop_path = r"C:\Users\Darsh\OneDrive\Desktop"
model_path = os.path.join(desktop_path, "heart_model.h5")
image_model_path = os.path.join(desktop_path, "heart_image_model.h5")
scaler_path = os.path.join(desktop_path, "scaler.pkl")

# --- INITIALIZE GLOBAL VARIABLES ---
model = None
image_model = None
scaler = None

# --- LOAD MODELS ---
def load_assets():
    global model, image_model, scaler
    try:
        # Load Main Heart Model
        if os.path.exists(model_path):
            model = load_model(model_path)
            print("Heart Model loaded.")
        
        # Load Heart Image Model
        if os.path.exists(image_model_path):
            image_model = load_model(image_model_path)
            print("Heart Image Model loaded.")
            
        # Load Scaler
        if os.path.exists(scaler_path):
            scaler = joblib.load(scaler_path)
            print("Scaler loaded.")
        
        # Final Verification
        missing = []
        if model is None: missing.append("heart_model.h5")
        if image_model is None: missing.append("heart_image_model.h5")
        if scaler is None: missing.append("scaler.pkl")
        
        if missing:
            print(f"Warning: The following files were not found: {', '.join(missing)}")
            
    except Exception as e:
        print(f"Error during asset loading: {e}")

load_assets()

def reset_fields():
    """Clears all inputs"""
    for entry in entries:
        entry.delete(0, tk.END)
        entry.insert(0, "0")
    result_label.config(text="READY", fg="#2c3e50")
    advice_label.config(text="Waiting for analysis", fg="#7f8c8d")

def show_risk_analysis_graph(prob, raw_vals):
    """Professional Factor Analysis Bar Chart"""
    labels = ['Age', 'BMI', 'Blood Pressure', 'Glucose', 'Cholesterol']
    
    age = raw_vals[0]
    height = raw_vals[2] / 100
    weight = raw_vals[3]
    bmi = weight / (height**2) if height > 0 else 0
    sys_bp = raw_vals[4]
    chol = raw_vals[6]
    gluc = raw_vals[7]
    
    intensities = [
        np.clip((age - 20) / 60, 0, 1),
        np.clip((bmi - 18) / 20, 0, 1),
        np.clip((sys_bp - 100) / 100, 0, 1),
        np.clip((gluc - 1) / 2, 0, 1),
        np.clip((chol - 1) / 2, 0, 1)
    ]
    
    plt.figure(figsize=(9, 5))
    colors = ['#3498db' if i < 0.4 else '#f1c40f' if i < 0.7 else '#e74c3c' for i in intensities]
    
    plt.barh(labels, intensities, color=colors, edgecolor='black', alpha=0.8)
    plt.axvline(x=prob, color='black', linestyle='--', linewidth=2, label=f'AI Total Risk: {prob:.2f}')
    
    plt.xlim(0, 1.1)
    plt.xlabel("Risk Contribution Level (0.0 = Safe, 1.0 = Critical)")
    plt.title(f"Clinical Risk Factor Decomposition (Confidence: {prob*100:.1f}%)")
    plt.legend()
    plt.grid(axis='x', linestyle=':', alpha=0.6)
    plt.tight_layout()
    plt.show()

def analyze_patient():
    # Check for primary clinical model and scaler
    if model is None or scaler is None:
        messagebox.showerror("System Error", "Required clinical models (heart_model.h5 or scaler.pkl) are missing from the desktop.")
        return

    try:
        raw_vals = [float(e.get().strip()) for e in entries]
        columns = ["age", "gender", "height", "weight", "ap_hi", "ap_lo", "cholesterol", "gluc", "smoke", "alco", "active"]
        df = pd.DataFrame([raw_vals], columns=columns)
        
        # Scaling and Prediction
        scaled = scaler.transform(df) 
        prob = float(model.predict(scaled, verbose=0)[0][0])

        if prob < 0.35:
            res_text, res_color = f"LOW RISK ({prob:.2f}) ✅", "#27ae60"
            advice = "Profile within healthy parameters. Maintain current lifestyle."
        elif 0.35 <= prob < 0.65:
            res_text, res_color = f"MODERATE ({prob:.2f}) ⚠️", "#f39c12"
            advice = "Caution: Significant risk factors detected. Monitoring recommended."
        else:
            res_text, res_color = f"HIGH RISK ({prob:.2f}) 🚨", "#e74c3c"
            advice = "Warning: Critical health profile. Immediate medical consultation advised."
            
        result_label.config(text=res_text, fg=res_color)
        advice_label.config(text=advice, fg="#2c3e50")
        
        show_risk_analysis_graph(prob, raw_vals)
            
    except Exception as e:
        messagebox.showerror("Error", f"Could not process input: {e}")

# --- UI DESIGN ---
root = tk.Tk()
root.title("Heart AI Pro - Clinical Factor Analysis")
root.geometry("520x880")
root.configure(bg="#fdfdfd")

tk.Label(root, text="Cardiovascular Factor Analyzer", font=("Helvetica", 16, "bold"), bg="#fdfdfd", fg="#2c3e50").pack(pady=15)

fields = [
    "Age (Years)", "Gender (1:F, 2:M)", "Height (cm)", "Weight (kg)", 
    "Sys BP (ap_hi)", "Dia BP (ap_lo)", "Cholesterol (1-3)", 
    "Glucose (1-3)", "Smoke (0/1)", "Alcohol (0/1)", "Active (0/1)"
]

entries = []
container = tk.Frame(root, bg="#fdfdfd")
container.pack(pady=5)

for f in fields:
    row = tk.Frame(container, bg="#fdfdfd")
    row.pack(fill="x", padx=20, pady=2)
    tk.Label(row, text=f, width=28, anchor="w", bg="#fdfdfd", font=("Arial", 9)).pack(side="left")
    e = tk.Entry(row, width=10, font=("Arial", 10), bd=1, relief="solid")
    e.insert(0, "0")
    e.pack(side="right")
    entries.append(e)

btn_frame = tk.Frame(root, bg="#fdfdfd")
btn_frame.pack(pady=25)

tk.Button(btn_frame, text="ANALYZE", command=analyze_patient, bg="#2980b9", fg="white", font=("Arial", 11, "bold"), width=15).pack(side="left", padx=10)
tk.Button(btn_frame, text="RESET", command=reset_fields, bg="#95a5a6", fg="white", font=("Arial", 11, "bold"), width=15).pack(side="right", padx=10)

result_label = tk.Label(root, text="READY", font=("Helvetica", 20, "bold"), bg="#fdfdfd", fg="#2c3e50")
result_label.pack()

advice_label = tk.Label(root, text="Waiting for analysis...", font=("Arial", 10, "italic"), bg="#fdfdfd", fg="#7f8c8d", wraplength=450)
advice_label.pack(pady=10)

# Alert user if heart_image_model specifically is missing, though it's not used for the numeric analyzer yet
if image_model is None:
    print("Note: heart_image_model.h5 was not found, but is not required for numeric analysis.")

root.mainloop()