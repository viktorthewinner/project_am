import tkinter as tk
from tkinter import filedialog, Button, Label, Canvas, BOTTOM, LEFT, RIGHT, StringVar, Entry
from tkinter import ttk
from PIL import ImageTk, Image
import numpy as np
import cv2
import os
import time
import json
from tensorflow.keras.models import load_model

# --- CONFIGURARE ȘI ÎNCĂRCARE DATE ---
MODEL_PATH = 'traffic_sign_model.h5'
FEEDBACK_DIR = 'feedback_data'
CLASSES_JSON = 'classes.json'
if not os.path.exists(FEEDBACK_DIR): os.makedirs(FEEDBACK_DIR)

DEFAULT_CLASSES = { 
    i: name for i, name in enumerate([
        'Limita 20km/h', 'Limita 30km/h', 'Limita 50km/h', 'Limita 60km/h', 'Limita 70km/h', 
        'Limita 80km/h', 'Sfarsit limita 80', 'Limita 100km/h', 'Limita 120km/h', 'Nu depasi', 
        'Camioane interzis', 'Prioritate intersectie', 'Drum prioritar', 'Cedeaza', 'Stop', 
        'Acces interzis', 'Greutate interzisa', 'Sens interzis', 'Atentie', 'Curba stanga', 
        'Curba dreapta', 'Curba dubla', 'Drum denivelat', 'Drum alunecos', 'Drum ingustat', 
        'Lucrari', 'Semafor', 'Pietoni', 'Copii', 'Biciclisti', 'Zapada', 
        'Animale', 'Sfarsit restrictii', 'Obligatoriu Dreapta', 'Obligatoriu Stanga', 
        'Obligatoriu Inainte', 'Inainte sau Dreapta', 'Inainte sau Stanga', 'Ocolire Dreapta', 
        'Ocolire Stanga', 'Sens Giratoriu', 'Sfarsit depasire', 'Sfarsit depasire camioane'
    ])
}

def load_classes():
    if os.path.exists(CLASSES_JSON):
        with open(CLASSES_JSON, 'r', encoding='utf-8') as f:
            data = json.load(f)
            return {int(k): v for k, v in data.items()}
    return DEFAULT_CLASSES.copy()

def save_classes(classes_dict):
    with open(CLASSES_JSON, 'w', encoding='utf-8') as f:
        json.dump(classes_dict, f, indent=4, ensure_ascii=False)

CLASSES_DICT = load_classes()
model = load_model(MODEL_PATH)

# --- APLICAȚIA ---
class TrafficSignApp:
    def __init__(self, root):
        self.root = root
        self.root.title("Traffic Sign: Auto-Detect & Manual Feedback")
        self.root.geometry("1200x950")
        self.root.configure(bg='#1e272e')

        self.orig_img = None
        self.scale = 1.0
        self.current_crop = None
        self.rect = None
        self.start_x = self.start_y = None

        # UI
        self.header = Label(root, text="Auto-detecția este activă. Poți desena și manual!", 
                            fg="white", bg='#1e272e', font=("Arial", 14, "bold"))
        self.header.pack(pady=10)

        self.canvas = Canvas(root, bg="#000000", width=850, height=600, cursor="cross")
        self.canvas.pack(expand=True)
        self.canvas.bind("<ButtonPress-1>", self.on_button_press)
        self.canvas.bind("<B1-Motion>", self.on_move_press)
        self.canvas.bind("<ButtonRelease-1>", self.on_button_release)

        self.ctrl_frame = tk.Frame(root, bg='#2f3640', padx=20, pady=20)
        self.ctrl_frame.pack(fill="x", side=BOTTOM)

        Button(self.ctrl_frame, text="📁 Încarcă Imagine", command=self.load_and_detect, 
               bg="#3498db", fg="white", font=("Arial", 10, "bold")).pack(side=LEFT, padx=10)
        
        Label(self.ctrl_frame, text="Clasă selectată:", fg="white", bg='#2f3640').pack(side=LEFT, padx=5)
        self.combo_classes = ttk.Combobox(self.ctrl_frame, state="readonly", width=30)
        self.refresh_dropdown()
        self.combo_classes.pack(side=LEFT, padx=5)

        Label(self.ctrl_frame, text="Nume Nou:", fg="#f1c40f", bg='#2f3640').pack(side=LEFT, padx=10)
        self.new_class_entry = Entry(self.ctrl_frame, width=15)
        self.new_class_entry.pack(side=LEFT, padx=5)

        Button(self.ctrl_frame, text="💾 Salvează Feedback", command=self.save_feedback, 
               bg="#2ecc71", fg="white", font=("Arial", 10, "bold")).pack(side=RIGHT, padx=10)

    def refresh_dropdown(self, select_name=None):
        names = [CLASSES_DICT[i] for i in sorted(CLASSES_DICT.keys())]
        self.combo_classes['values'] = names
        self.combo_classes.set(select_name if select_name else names[0])

    def auto_detect(self, img_bgr):
        """ Scanează imaginea pentru a găsi semne cunoscute automat """
        img_copy = img_bgr.copy()
        gray = cv2.cvtColor(cv2.bilateralFilter(img_bgr, 9, 75, 75), cv2.COLOR_BGR2GRAY)
        high_thresh, _ = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        edged = cv2.Canny(gray, 0.5 * high_thresh, high_thresh)
        contours, _ = cv2.findContours(cv2.dilate(edged, None), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        for cnt in contours:
            area = cv2.contourArea(cnt)
            if 400 < area < 40000:
                x, y, w, h = cv2.boundingRect(cnt)
                if 0.7 <= float(w)/h <= 1.3:
                    roi = cv2.resize(img_bgr[y:y+h, x:x+w], (30, 30))
                    roi_rgb = cv2.cvtColor(roi, cv2.COLOR_BGR2RGB)
                    pred = model.predict(np.expand_dims(roi_rgb, axis=0), verbose=0)
                    if np.max(pred) > 0.90: # Doar detecții sigure
                        idx = np.argmax(pred)
                        label = f"{CLASSES_DICT[idx]} {int(np.max(pred)*100)}%"
                        cv2.rectangle(img_copy, (x, y), (x+w, y+h), (0, 255, 0), 2)
                        cv2.putText(img_copy, label, (x, y-10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
        return img_copy

    def load_and_detect(self):
        path = filedialog.askopenfilename()
        if not path: return
        
        self.orig_bgr = cv2.imread(path)
        detected_bgr = self.auto_detect(self.orig_bgr)
        self.orig_img = cv2.cvtColor(detected_bgr, cv2.COLOR_BGR2RGB)
        
        h, w, _ = self.orig_img.shape
        self.scale = min(850/w, 600/h)
        new_w, new_h = int(w * self.scale), int(h * self.scale)
        
        display_img = Image.fromarray(self.orig_img).resize((new_w, new_h))
        self.tk_img = ImageTk.PhotoImage(display_img)
        self.canvas.config(width=new_w, height=new_h)
        self.canvas.delete("all")
        self.canvas.create_image(0, 0, anchor=tk.NW, image=self.tk_img)

    def on_button_press(self, event):
        self.start_x, self.start_y = event.x, event.y
        self.rect = self.canvas.create_rectangle(self.start_x, self.start_y, 1, 1, outline='lime', width=3)

    def on_move_press(self, event):
        self.canvas.coords(self.rect, self.start_x, self.start_y, event.x, event.y)

    def on_button_release(self, event):
        if self.orig_img is None: return
        x1, y1 = int(self.start_x / self.scale), int(self.start_y / self.scale)
        x2, y2 = int(event.x / self.scale), int(event.y / self.scale)
        x1, x2, y1, y2 = min(x1, x2), max(x1, x2), min(y1, y2), max(y1, y2)
        # Folosim bgr-ul original fără desenele verzi pentru crop
        self.current_crop = cv2.cvtColor(self.orig_bgr[y1:y2, x1:x2], cv2.COLOR_BGR2RGB)
        
        if self.current_crop.size > 0:
            roi = cv2.resize(self.current_crop, (30, 30))
            pred = model.predict(np.expand_dims(roi, axis=0), verbose=0)
            idx = np.argmax(pred)
            if idx in CLASSES_DICT: self.combo_classes.set(CLASSES_DICT[idx])

    def save_feedback(self):
        if self.current_crop is None: return
        new_name = self.new_class_entry.get().strip()
        
        if new_name:
            if new_name in CLASSES_DICT.values():
                class_id = list(CLASSES_DICT.keys())[list(CLASSES_DICT.values()).index(new_name)]
            else:
                class_id = max(CLASSES_DICT.keys()) + 1
                CLASSES_DICT[class_id] = new_name
                save_classes(CLASSES_DICT)
                self.refresh_dropdown(select_name=new_name)
        else:
            class_id = list(CLASSES_DICT.keys())[list(CLASSES_DICT.values()).index(self.combo_classes.get())]

        target_path = os.path.join(FEEDBACK_DIR, str(class_id))
        if not os.path.exists(target_path): os.makedirs(target_path)
        
        final_roi = cv2.resize(self.current_crop, (30, 30))
        cv2.imwrite(os.path.join(target_path, f"fb_{int(time.time()*1000)}.png"), cv2.cvtColor(final_roi, cv2.COLOR_RGB2BGR))
        self.header.config(text=f"Salvat: {CLASSES_DICT[class_id]}", fg="#2ecc71")
        self.new_class_entry.delete(0, tk.END)

if __name__ == "__main__":
    root = tk.Tk()
    ttk.Style().theme_use('clam')
    app = TrafficSignApp(root)
    root.mainloop()