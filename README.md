# Machine-Learning
# ==========================================
# 🧠 SMART MEDICINE AI (FINAL BALANCED A+ VERSION)
# ==========================================

!pip install easyocr gTTS albumentations -q

import os, cv2, numpy as np
import tensorflow as tf
import easyocr
import albumentations as A
import matplotlib.pyplot as plt
import seaborn as sns

from tensorflow.keras import layers, models, applications
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.utils import resample, class_weight

# ==========================================
# 📂 DATASETS
# ==========================================
PATH_CLEAN = "/kaggle/input/datasets/pkdarabi/the-drug-name-detection-dataset/train/images"
PATH_REAL  = "/kaggle/input/datasets/aryashah2k/mobile-captured-pharmaceutical-medication-packages/Mobile-Captured Pharmaceutical Medication Packages"

reader = easyocr.Reader(['en'])

# ==========================================
# 🔧 AUGMENTATION
# ==========================================
aug = A.Compose([
    A.Resize(224, 224),
    A.HorizontalFlip(p=0.5),
    A.RandomBrightnessContrast(p=0.3),
    A.GaussNoise(p=0.2),
])

# ==========================================
# 🧠 WEAK LABELING (IMPROVED + STABLE)
# ==========================================
def label_image(img, source):
    gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
    blur = cv2.Laplacian(gray, cv2.CV_64F).var()
    text = reader.readtext(img)

    text_score = len(text)

    if source == "clean":
        return 0 if blur > 60 and text_score > 0 else 1
    else:
        return 1 if blur < 70 or text_score == 0 else 0

# ==========================================
# 📊 DATA LOADING
# ==========================================
def load_data(limit=2000):
    X, y = [], []

    def process(path, source, max_items):
        count = 0
        for root, _, files in os.walk(path):
            for f in files:
                if f.endswith(('.jpg', '.png')):
                    img = cv2.imread(os.path.join(root, f))
                    if img is None:
                        continue

                    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
                    img = cv2.resize(img, (224, 224))

                    label = label_image(img, source)

                    X.append(img / 255.0)
                    y.append(label)

                    count += 1
                    if count >= max_items:
                        return

    print("📊 Loading Clean Dataset...")
    process(PATH_CLEAN, "clean", limit // 2)

    print("📊 Loading Real Dataset...")
    process(PATH_REAL, "real", limit // 2)

    return np.array(X), np.array(y)

# ==========================================
# ✔ LOAD DATA
# ==========================================
X, y = load_data()

print("Original distribution:", np.bincount(y))

# ==========================================
# 🔥 BALANCING (CRITICAL FIX)
# ==========================================
X = np.array(X)
y = np.array(y)

X0 = X[y == 0]
X1 = X[y == 1]

# oversample minority class
X1_up = resample(X1, replace=True, n_samples=len(X0), random_state=42)

X_bal = np.concatenate([X0, X1_up])
y_bal = np.array([0]*len(X0) + [1]*len(X1_up))

print("Balanced distribution:", np.bincount(y_bal))

# ==========================================
# TRAIN TEST SPLIT
# ==========================================
X_train, X_test, y_train, y_test = train_test_split(
    X_bal, y_bal,
    test_size=0.2,
    stratify=y_bal,
    random_state=42
)

# ==========================================
# CLASS WEIGHTS (VERY IMPORTANT)
# ==========================================
weights = class_weight.compute_class_weight(
    class_weight='balanced',
    classes=np.unique(y_train),
    y=y_train
)

class_weights = dict(zip(np.unique(y_train), weights))

print("Class weights:", class_weights)

# ==========================================
# 🧠 MODEL
# ==========================================
def build_model():

    base = applications.EfficientNetB0(
        include_top=False,
        weights='imagenet',
        input_shape=(224,224,3)
    )

    base.trainable = False

    model = models.Sequential([
        base,
        layers.GlobalAveragePooling2D(),
        layers.BatchNormalization(),
        layers.Dense(256, activation='relu'),
        layers.Dropout(0.4),
        layers.Dense(2, activation='softmax')
    ])

    model.compile(
        optimizer=tf.keras.optimizers.Adam(1e-4),
        loss='sparse_categorical_crossentropy',
        metrics=['accuracy']
    )

    return model

model = build_model()

# ==========================================
# 🚀 TRAINING
# ==========================================
callbacks = [
    EarlyStopping(patience=4, restore_best_weights=True),
    ReduceLROnPlateau(patience=2, factor=0.5)
]

print("🚀 Training Phase 1...")
model.fit(
    X_train, y_train,
    validation_data=(X_test, y_test),
    epochs=10,
    batch_size=16,
    class_weight=class_weights,
    callbacks=callbacks
)

# ==========================================
# 🔥 FINE TUNING
# ==========================================
print("🔥 Fine-tuning...")

model.layers[0].trainable = True

model.compile(
    optimizer=tf.keras.optimizers.Adam(1e-5),
    loss='sparse_categorical_crossentropy',
    metrics=['accuracy']
)

model.fit(
    X_train, y_train,
    validation_data=(X_test, y_test),
    epochs=5,
    batch_size=16,
    class_weight=class_weights
)

# ==========================================
# 📊 EVALUATION
# ==========================================
y_pred = np.argmax(model.predict(X_test), axis=1)

print("\n📊 FINAL REPORT")
print(classification_report(y_test, y_pred, digits=4))

cm = confusion_matrix(y_test, y_pred)

plt.figure(figsize=(5,4))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues')
plt.title("FINAL BALANCED CONFUSION MATRIX")
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.show()
