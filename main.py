import cv2
import tkinter as tk
from PIL import Image, ImageTk
import numpy as np
import json
import os
from tensorflow.keras.models import load_model

MODEL_PATH = 'traffic_sign_model.h5'
CLASSES_JSON = 'classes.json'

def load_classes():
    if os.path.exists(CLASSES_JSON):
        with open(CLASSES_JSON, 'r', encoding='utf-8') as f:
            data = json.load(f)
            return {int(k): v for k, v in data.items()}
    return {i: f"Semn {i}" for i in range(43)}

class AplicatieDetectieSemne:
    def __init__(self, fereastra):
        self.fereastra = fereastra
        self.fereastra.title("Detecție Semne Rutiere - Real Time")
        
        print("Se încarcă modelul...")
        self.model = load_model(MODEL_PATH)
        self.classes = load_classes()
        
        self.video = cv2.VideoCapture(0)
        
        self.label_video = tk.Label(fereastra)
        self.label_video.pack(padx=10, pady=10)
        
        self.btn_inchide = tk.Button(fereastra, text="Închide Aplicația", command=self.inchide, 
                                     bg="#e74c3c", fg="white", font=("Arial", 10, "bold"))
        self.btn_inchide.pack(pady=5)
        
        self.actualizeaza_cadru()

    def detecteaza_semne(self, cadru):
        img_display = cadru.copy()
        
        gray = cv2.cvtColor(cv2.bilateralFilter(cadru, 9, 75, 75), cv2.COLOR_BGR2GRAY)
        high_thresh, _ = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        edged = cv2.Canny(gray, 0.5 * high_thresh, high_thresh)
        edged = cv2.dilate(edged, None, iterations=1)

        contours, _ = cv2.findContours(edged, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        for contour in contours:
            area = cv2.contourArea(contour)
            if 500 < area < 50000:
                x, y, w, h = cv2.boundingRect(contour)
                aspect_ratio = float(w)/h
                
                if 0.7 <= aspect_ratio <= 1.3:
                    roi = cadru[y:y+h, x:x+w]
                    if roi.size == 0: continue
                    
                    roi_rgb = cv2.cvtColor(roi, cv2.COLOR_BGR2RGB)
                    roi_resized = cv2.resize(roi_rgb, (30, 30))
                    roi_batch = np.expand_dims(roi_resized, axis=0)

                    pred = self.model.predict(roi_batch, verbose=0)
                    confidence = np.max(pred)
                    
                    if confidence > 0.90:
                        class_idx = np.argmax(pred)
                        text = f"{self.classes.get(class_idx, 'Necunoscut')} ({int(confidence*100)}%)"
                        
                        cv2.rectangle(img_display, (x, y), (x + w, y + h), (0, 255, 0), 2)
                        cv2.putText(img_display, text, (x, y - 10), 
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
        
        return img_display

    def actualizeaza_cadru(self):
        succes, cadru = self.video.read()
        
        if succes:
            cadru_detectat = self.detecteaza_semne(cadru)
            cadru_rgb = cv2.cvtColor(cadru_detectat, cv2.COLOR_BGR2RGB)
            
            img = Image.fromarray(cadru_rgb)
            img_tk = ImageTk.PhotoImage(image=img)
            
            self.label_video.img_tk = img_tk
            self.label_video.configure(image=img_tk)
        
        self.fereastra.after(10, self.actualizeaza_cadru)

    def inchide(self):
        self.video.release()
        self.fereastra.destroy()

if __name__ == "__main__":
    root = tk.Tk()
    app = AplicatieDetectieSemne(root)
    root.mainloop()