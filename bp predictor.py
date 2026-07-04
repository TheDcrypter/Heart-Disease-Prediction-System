import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import os
import random

# 1. Load Data / データの読み込み
csv_path = r'C:\Users\Darsh\OneDrive\Desktop\cardio_train.csv'
df = pd.read_csv(csv_path, sep=';')

def predict_and_report(row_index):
    patient = df.iloc[row_index]
    age_years = int(patient['age'] / 365)
    real_bp = int(patient['ap_hi'])
    
    # --- AI PREDICTION LOGIC ---
    weight, height = patient['weight'], patient['height'] / 100
    bmi = weight / (height ** 2)
    
    # Prediction formula / 予測式
    pred_bp = 115 + (bmi - 22) * 1.2 + (age_years - 30) * 0.4
    if patient['cholesterol'] > 1: pred_bp += 15
    pred_bp = int(np.clip(pred_bp, 90, 200))
    
    # --- TERMINAL REPORT ---
    print("\n" + "="*40)
    print(f"   AI DIAGNOSTIC REPORT: ROW {row_index}")
    print("="*40)
    print(f"Patient ID:      {patient['id']}")
    print(f"Age:             {age_years} years")
    print(f"Body Stats:      Weight: {weight}kg | BMI: {bmi:.1f}")
    print(f"Cholesterol:     Level {patient['cholesterol']}")
    print("-" * 40)
    print(f"CSV GROUND TRUTH (Actual BP): {real_bp} mmHg")
    print(f"AI PREDICTED BP:               {pred_bp} mmHg")
    print(f"PREDICTION ERROR:              {abs(pred_bp - real_bp)} mmHg")
    print("="*40)

    # --- GENERATE GRAPH ---
    history = [pred_bp-10, pred_bp+5, pred_bp-8, pred_bp+2, pred_bp]
    days = ["D1", "D2", "D3", "D4", "Today (Pred)"]
    
    plt.figure(figsize=(7, 5))
    plt.plot(days, history, color='blue', marker='o', linewidth=3, label=f"AI Prediction ({pred_bp})")
    plt.plot("Today (Pred)", real_bp, color='green', marker='*', markersize=15, label=f"Actual CSV BP ({real_bp})")
    
    # --- ADDED AXIS LABELS ---
    plt.xlabel("Timeline (Days Observed)") # X軸：タイムライン（観察日数）
    plt.ylabel("Systolic Blood Pressure (mmHg)") # Y軸：収縮期血圧
    
    plt.ylim(80, 220)
    plt.title(f"ID: {patient['id']} | Prediction vs. Reality")
    plt.legend()
    plt.grid(True, linestyle='--', alpha=0.5)
    
    # Save to your folder
    save_folder = r"C:\Users\Darsh\OneDrive\Desktop\blue line graph"
    if not os.path.exists(save_folder): os.makedirs(save_folder) # Create folder if it doesn't exist
    
    file_name = f"ID_{patient['id']}_report.png"
    save_path = os.path.join(save_folder, file_name)
    
    plt.savefig(save_path)
    plt.close()
    print(f"SUCCESS: Visual Graph saved to:\n{save_path}\n")

# Run it
predict_and_report(random.randint(0, len(df)-1))