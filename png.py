import pandas as pd
import numpy as np
import tensorflow as tf
from tensorflow.keras import layers, models

# 1. Load CSV and sample (CSVの読み込みとサンプリング)
csv_path = r"C:\Users\Darsh\OneDrive\Desktop\cardio_train.csv"
df = pd.read_csv(csv_path, sep=';')
df = df.sample(20000) # 20k is the sweet spot / 2万枚がベストバランス

images = []
labels = []

print("🚀 Generating BOLD dots in RAM...")

for i, row in df.iterrows():
    img = np.zeros((64, 64), dtype=np.float32)
    
    # Normalize coordinates / 座標の正規化
    x = int(np.clip((row['ap_hi'] - 80) / (220 - 80) * 63, 0, 63))
    y = int(np.clip((row['age'] - 10000) / (25000 - 10000) * 63, 0, 63))
    
    # DRAW BOLD DOT (3x3) - This makes the "signal" loud for the AI
    # 太い点(3x3)を描画 - これでAIに信号がはっきり伝わります
    img[max(0, y-1):y+2, max(0, x-1):x+2] = 1.0
    
    images.append(img)
    labels.append(row['cardio'])

X = np.array(images).reshape(-1, 64, 64, 1)
y = np.array(labels)

# 2. Build a more sensitive CNN (より感度の高いCNNの構築)
model = models.Sequential([
    layers.Input(shape=(64, 64, 1)),
    layers.Conv2D(16, (3, 3), activation='relu'),
    layers.MaxPooling2D((2, 2)),
    layers.Flatten(),
    layers.Dense(32, activation='relu'),
    layers.Dense(1, activation='sigmoid')
])

model.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])

print("🧠 Training started...")
model.fit(X, y, epochs=10, batch_size=32, validation_split=0.2)

# Save as .h5 for your GUI
model.save(r'C:\Users\Darsh\OneDrive\Desktop\heart_image_model.h5')
print("✨ SUCCESS! The 'Bold' brain is ready.")