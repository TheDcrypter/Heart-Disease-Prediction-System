import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from tensorflow.keras.models import load_model
import warnings
import os

os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3' 
warnings.filterwarnings("ignore", category=UserWarning)

# --- PATH CONFIGURATION ---
base_path = r"C:\Users\Darsh\OneDrive\Desktop"
csv_path = os.path.join(base_path, "heart_disease_risk_dataset_earlymed.csv")
model_path = os.path.join(base_path, "heart_model.h5")

# 1. Setup Data & Scaler
if not os.path.exists(csv_path):
    print(f"❌ CSV file not found at {csv_path}")
    print(f"❌ CSVファイルが {csv_path} に見つかりません。")
    exit()

df = pd.read_csv(csv_path)
df.columns = df.columns.str.strip()

# Prepare features for the scaler
# Assuming 'Heart_Risk' is the target column
if 'Heart_Risk' in df.columns:
    X = df.drop(columns=['Heart_Risk'])
else:
    X = df

feature_names = X.columns.tolist()

scaler = StandardScaler()
scaler.fit(X)

# 2. Load Model
if not os.path.exists(model_path):
    print(f"❌ Model file not found at {model_path}")
    print(f"❌ モデルファイルが見つかりません。'heart_model.h5' をデスクトップに置いてください。")
    exit()

model = load_model(model_path)
print(f"✅ AI Model Loaded! Model expects {len(feature_names)} features.")
print(f"✅ AIモデルが読み込まれました！このモデルは {len(feature_names)} 個の項目を必要とします。")

def check_patient():
    print("\n--- Enter Patient Details / 患者の詳細を入力してください ---")
    patient_data = []
    
    try:
        # Loop through EVERY column name found in the CSV
        for col in feature_names:
            val = input(f"{col}: ").strip()
            patient_data.append(float(val))

        # Create DataFrame with correct feature names
        data_df = pd.DataFrame([patient_data], columns=feature_names)
        
        # Scale and Predict
        input_scaled = scaler.transform(data_df)
        prediction = model.predict(input_scaled, verbose=0)
        raw_score = float(prediction[0][0])
        
        print("\n" + "="*30)
        
        # Risk Logic
        if raw_score > 0.5:
            status = "HIGH RISK / 高リスク ⚠️"
            confidence = raw_score * 100
        else:
            status = "LOW RISK / 低リスク ✅"
            confidence = (1 - raw_score) * 100
            
        print(f"Result / 結果: {status}")
        print(f"Confidence / 確信度: {confidence:.2f}%")
        print("="*30)
        
    except ValueError:
        print(f"\n❌ Input Error: Please enter numbers only.")
        print(f"入力エラー: 数字のみを入力してください。")
    except Exception as e:
        print(f"❌ Error: {e}")
        print(f"エラーが発生しました: {e}")

# 3. Main Loop
if __name__ == "__main__":
    while True:
        check_patient()
        cont = input("\nCheck another person? (y/n) / 他の人をチェックしますか？: ").strip().lower()
        if cont != 'y':
            print("Exiting... / 終了します...")
            break