import numpy as np
import os
from PIL import Image
from sklearn.model_selection import train_test_split
from tensorflow.keras.utils import to_categorical
from tensorflow.keras.models import Sequential, load_model
from tensorflow.keras.layers import Conv2D, MaxPool2D, Dense, Flatten, Dropout
import json

with open('classes.json', 'r', encoding='utf-8') as f:
    classes_dict = json.load(f)
    num_classes = len(classes_dict)

base_path = 'archive'
train_path = os.path.join(base_path, 'Train')

data = []
labels = []

print(f"Se re-antrenează modelul pe toate cele {num_classes} clase...")

for i in range(num_classes):
    path = os.path.join(train_path, str(i))
    if not os.path.exists(path): continue
    images = os.listdir(path)
    
    for a in images:
        try:
            image = Image.open(os.path.join(path, a)).convert('RGB')
            image = image.resize((30, 30))
            data.append(np.array(image))
            labels.append(i)
        except:
            continue

data = np.array(data)
labels = np.array(labels)

X_train, X_val, y_train, y_val = train_test_split(data, labels, test_size=0.2, random_state=42)
y_train = to_categorical(y_train, num_classes)
y_val = to_categorical(y_val, num_classes)

model = Sequential([
    Conv2D(filters=32, kernel_size=(5,5), activation='relu', input_shape=(30,30,3)),
    Conv2D(filters=32, kernel_size=(5,5), activation='relu'),
    MaxPool2D(pool_size=(2, 2)),
    Dropout(0.25),
    
    Conv2D(filters=64, kernel_size=(3,3), activation='relu'),
    Conv2D(filters=64, kernel_size=(3,3), activation='relu'),
    MaxPool2D(pool_size=(2, 2)),
    Dropout(0.25),
    
    Flatten(),
    Dense(256, activation='relu'),
    Dropout(0.5),
    Dense(num_classes, activation='softmax')
])

model.compile(loss='categorical_crossentropy', optimizer='adam', metrics=['accuracy'])

model.fit(X_train, y_train, batch_size=32, epochs=20, validation_data=(X_val, y_val))

model.save("traffic_sign_model.h5")
print("Modelul a fost resetat și antrenat corect pe tot setul de date!")