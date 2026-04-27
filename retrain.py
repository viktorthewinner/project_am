import os
import numpy as np
from PIL import Image
import json
import shutil  
import tensorflow as tf
from tensorflow.keras.models import load_model, Model
from tensorflow.keras.layers import Dense, Input
from tensorflow.keras.utils import to_categorical
from tensorflow.keras.optimizers import Adam

MODEL_PATH = 'traffic_sign_model.h5'
FEEDBACK_DIR = 'feedback_data'
CLASSES_JSON = 'classes.json'
ARCHIVE_TRAIN_DIR = os.path.join('archive', 'Train')

def load_class_count():
    if os.path.exists(CLASSES_JSON):
        with open(CLASSES_JSON, 'r', encoding='utf-8') as f:
            data = json.load(f)
            return len(data)
    return 43 

def retrain_model():
    if not os.path.exists(FEEDBACK_DIR) or not os.listdir(FEEDBACK_DIR):
        print("[-] Nu există date noi în feedback_data.")
        return

    print("[+] Se încarcă modelul...")
    old_model = load_model(MODEL_PATH)
    num_classes_needed = load_class_count()
    current_model_output = old_model.layers[-1].units
    
    if num_classes_needed > current_model_output:
        print(f"[!] Update arhitectură: {current_model_output} -> {num_classes_needed}")
        inputs = Input(shape=(30, 30, 3))
        x = inputs
        for layer in old_model.layers[:-1]:
            x = layer(x)
        outputs = Dense(num_classes_needed, activation='softmax', name='classifier_v2')(x)
        model = Model(inputs=inputs, outputs=outputs)
    else:
        model = old_model

    model.compile(loss='categorical_crossentropy', optimizer=Adam(learning_rate=0.0001), metrics=['accuracy'])

    new_data = []
    new_labels = []
    processed_files = [] 

    for class_id_str in os.listdir(FEEDBACK_DIR):
        class_path = os.path.join(FEEDBACK_DIR, class_id_str)
        if os.path.isdir(class_path):
            for img_name in os.listdir(class_path):
                img_full_path = os.path.join(class_path, img_name)
                try:
                    img = Image.open(img_full_path).convert('RGB').resize((30, 30))
                    new_data.append(np.array(img))
                    new_labels.append(int(class_id_str))
                    processed_files.append((img_full_path, class_id_str, img_name))
                except Exception as e:
                    print(f"[!] Eroare imagine {img_name}: {e}")

    if not new_data: return

    X_train = np.array(new_data)
    y_train = to_categorical(np.array(new_labels), num_classes_needed)

    print(f"[+] Re-antrenare pe {len(X_train)} mostre noi...")
    model.fit(X_train, y_train, epochs=10, batch_size=4, shuffle=True)

    model.save(MODEL_PATH)
    print("[+] Model salvat!")

    print("[+] Se mută fișierele în setul de antrenament principal...")
    for old_path, class_id, name in processed_files:
        target_dir = os.path.join(ARCHIVE_TRAIN_DIR, class_id)
        if not os.path.exists(target_dir):
            os.makedirs(target_dir)
        
        target_path = os.path.join(target_dir, name)
        
        if os.path.exists(target_path):
            name = f"moved_{int(time.time())}_{name}"
            target_path = os.path.join(target_dir, name)
            
        try:
            shutil.move(old_path, target_path)
        except Exception as e:
            print(f"[!] Nu s-a putut muta {name}: {e}")

    print("[+] Mutare finalizată. Folderul feedback_data este acum curat.")

if __name__ == "__main__":
    import time 
    retrain_model()