import tkinter as tk
from tkinter import filedialog, messagebox
import cv2
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg

# --- THE "KHA_JI" LOGIC ENGINE ---
def calculate_risk(age, bp):
    score = 0
    if bp > 140: score += 0.4
    if bp > 180: score += 0.3
    if age > 50: score += 0.2
    if age > 60: score += 0.1
    prediction = np.clip(score + np.random.uniform(-0.05, 0.05), 0.1, 0.98)
    return prediction

def scan_chart():
    file_path = filedialog.askopenfilename()
    if not file_path: return

    try:
        img = cv2.imread(file_path)
        hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
        
        # Detect Blue Line / 青色の検出
        lower_blue = np.array([100, 50, 50])
        upper_blue = np.array([140, 255, 255])
        mask = cv2.inRange(hsv, lower_blue, upper_blue)
        
        # Focus on "Today" (Right 20% of the image)
        # 「Today」の列（画像の右側20%）に焦点を当てます
        width = mask.shape[1]
        today_area = mask[:, int(width*0.8):]
        
        points = np.column_stack(np.where(today_area > 0))
        if len(points) == 0:
            messagebox.showerror("Error", "No blue line detected!")
            return
            
        # Get the average height of the blue pixels in the "Today" column
        avg_py = np.mean(points[:, 0])
        
        # --- PRECISE CALIBRATION (一致させるための調整) ---
        # Matches the 80-220 scale with 'tight' margins
        img_h = img.shape[0]
        # Adjusting for the small padding added by matplotlib 'tight' layout
        top_margin = img_h * 0.08 
        bottom_margin = img_h * 0.92
        usable_h = bottom_margin - top_margin
        
        # Map pixel to BP / ピクセルを血圧値にマッピング
        relative_pos = (bottom_margin - avg_py) / usable_h
        extracted_bp = 80 + (relative_pos * (220 - 80))
        extracted_bp = round(extracted_bp, 1) # Matches terminal display
        
        # Default age (You can make this dynamic later)
        age = 63 

        # 3. Update the Black Box Vision (Up=Old, Right=Risky)
        vision_img = np.zeros((64, 64), dtype=np.float32)
        x_coord = int(np.clip((extracted_bp - 80) / (220 - 80) * 63, 0, 63))
        y_coord = 63 - int(np.clip((age*365 - 10000) / (25000 - 10000) * 63, 0, 63))
        
        # Draw the AI "Focus" dot
        vision_img[max(0, y_coord-2):y_coord+3, max(0, x_coord-2):x_coord+3] = 1.0
        
        ax.clear()
        ax.imshow(vision_img, cmap='gray')
        ax.axis('off')
        canvas.draw()
        
        # 4. Result Display / 結果の表示
        prediction = calculate_risk(age, extracted_bp)
        res, col = ("HIGH RISK", "red") if extracted_bp >= 140 else ("HEALTHY", "green")
        
        label_result.config(
            text=f"Detected BP: {extracted_bp}\nAI Result: {res}\nConfidence: {prediction*100:.1f}%", 
            fg=col
        )

    except Exception as e:
        messagebox.showerror("Error", f"Processing failed: {e}")

# --- UI SETUP ---
root = tk.Tk()
root.title("Kha_ji Final Scanner")
root.geometry("400x600")

tk.Label(root, text="Step 1: Upload Patient Chart", font=("Arial", 10, "bold")).pack(pady=10)
tk.Button(root, text="SELECT BLUE LINE GRAPH", command=scan_chart, bg="blue", fg="white", font=("Arial", 10, "bold")).pack(pady=10)

tk.Label(root, text="Step 2: AI Visual Interpretation", font=("Arial", 10, "bold")).pack(pady=10)

fig, ax = plt.subplots(figsize=(3, 3), facecolor='black')
canvas = FigureCanvasTkAgg(fig, master=root)
canvas.get_tk_widget().pack()

label_result = tk.Label(root, text="Waiting for graph upload...", font=("Arial", 12, "bold"))
label_result.pack(pady=20)

root.mainloop()