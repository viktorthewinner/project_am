import tkinter as tk
from tkinter import messagebox
import cv2
import numpy as np
import pandas as pd
from PIL import Image, ImageTk
from tensorflow.keras.models import load_model
import os

# --- 1. CONFIGURARE ȘI ÎNCĂRCARE DATE ---
MODEL_PATH = 'traffic_sign_model.h5'
CSV_PATH = 'Meta.csv'

try:
    # Încărcare Model
    model = load_model(MODEL_PATH)
    
    # Încărcare Clase din Meta.csv
    if os.path.exists(CSV_PATH):
        df = pd.read_csv(CSV_PATH)
        # Verificăm coloanele (GTSRB are de obicei 'ClassId' și 'Path' sau 'Name')
        # Creăm un dicționar pentru acces rapid
        class_names = dict(zip(df.ClassId, df.ClassId)) 
        # Notă: Dacă Meta.csv are o coloană de text, înlocuiește al doilea df.ClassId cu numele coloanei
    else:
        class_names = {i: f"Semn {i}" for i in range(43)}
except Exception as e:
    print(f"Eroare la inițializare: {e}")

# Parametri detecție (ajustați pentru viteză în timp real)
WINDOW_SIZE = (80, 80) 
STRIDE = 40 
CONFIDENCE_THRESHOLD = 0.99 # Prag mare pentru a evita alarmele false de la fundal

class TrafficApp:
    def __init__(self, window):
        self.window = window
        self.window.title("AI Traffic Scanner - Real Time")
        self.window.geometry("700x750")
        self.window.configure(bg="#121212")

        self.cap = None
        self.running = False

        # --- UI ---
        tk.Label(window, text="Monitorizare Semne Rutiere", font=("Arial", 22, "bold"), 
                 bg="#121212", fg="#3d5afe").pack(pady=20)

        self.canvas = tk.Canvas(window, width=640, height=480, bg="#1e1e1e", highlightthickness=0)
        self.canvas.pack(pady=10)

        self.btn_frame = tk.Frame(window, bg="#121212")
        self.btn_frame.pack(pady=20)

        self.btn_start = tk.Button(self.btn_frame, text="PORNEȘTE CAMERA", command=self.start_camera, 
                                   bg="#3d5afe", fg="white", font=("Arial", 12, "bold"), padx=20, pady=10, bd=0)
        self.btn_start.grid(row=0, column=0, padx=10)

        self.btn_stop = tk.Button(self.btn_frame, text="OPREȘTE CAMERA", command=self.stop_camera, 
                                  bg="#424242", fg="white", font=("Arial", 12, "bold"), padx=20, pady=10, bd=0, state=tk.DISABLED)
        self.btn_stop.grid(row=0, column=1, padx=10)

        self.lbl_info = tk.Label(window, text="Sistem pregătit.", bg="#121212", fg="#757575")
        self.lbl_info.pack()

    def start_camera(self):
        # Folosim index 0 și DirectShow pentru compatibilitate Windows
        self.cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
        if not self.cap.isOpened():
            messagebox.showerror("Eroare", "Camera nu a fost găsită!")
            return

        self.running = True
        self.btn_start.config(state=tk.DISABLED)
        self.btn_stop.config(state=tk.NORMAL)
        self.update_loop()

    def stop_camera(self):
        self.running = False
        if self.cap:
            self.cap.release()
        self.canvas.delete("all")
        self.btn_start.config(state=tk.NORMAL)
        self.btn_stop.config(state=tk.DISABLED)

    def update_loop(self):
        if self.running:
            ret, frame = self.cap.read()
            if ret:
                # 1. Redimensionare pentru viteză
                frame = cv2.resize(frame, (640, 480))
                display_frame = frame.copy()

                # 2. Detecție (Sliding Window simplificat pe zona centrală)
                # Notă: Scanăm doar o porțiune pentru a menține FPS-ul utilizabil
                h, w = frame.shape[:2]
                
                # Exemplu de scanare rapidă (doar câteva ferestre cheie)
                # Într-o soluție reală, aici ar rula YOLO. Cu CNN-ul tău facem scanare rară:
                for y in range(0, h - WINDOW_SIZE[1], STRIDE):
                    for x in range(0, w - WINDOW_SIZE[0], STRIDE):
                        roi = frame[y:y+WINDOW_SIZE[1], x:x+WINDOW_SIZE[0]]
                        
                        # Preprocesare ROI
                        img = cv2.cvtColor(roi, cv2.COLOR_BGR2RGB)
                        img = cv2.resize(img, (30, 30))
                        img = img.astype("float") / 255.0
                        img = np.expand_dims(img, axis=0)

                        # Predicție
                        preds = model.predict(img, verbose=0)
                        confidence = np.max(preds)
                        
                        if confidence > CONFIDENCE_THRESHOLD:
                            class_id = np.argmax(preds)
                            label = class_names.get(class_id, f"ID {class_id}")
                            
                            # Desenare pe ecran
                            cv2.rectangle(display_frame, (x, y), (x+WINDOW_SIZE[0], y+WINDOW_SIZE[1]), (0, 255, 0), 2)
                            cv2.putText(display_frame, f"{label} ({confidence:.2f})", (x, y-10), 
                                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)

                # 3. Conversie pentru interfață
                cv_img = cv2.cvtColor(display_frame, cv2.COLOR_BGR2RGB)
                img_tk = ImageTk.PhotoImage(image=Image.fromarray(cv_img))
                self.canvas.create_image(0, 0, anchor=tk.NW, image=img_tk)
                self.canvas.image = img_tk

            self.window.after(10, self.update_loop)

# Pornire
if __name__ == "__main__":
    root = tk.Tk()
    app = TrafficApp(root)
    root.mainloop()