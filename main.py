import os
import pandas as pd
import numpy as np
import tensorflow as tf
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.models import Model
from tensorflow.keras.layers import Dense, GlobalAveragePooling2D, Dropout
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.callbacks import EarlyStopping
from sklearn.model_selection import train_test_split
from sklearn.metrics import confusion_matrix, classification_report
BASE_DIR = "."
IMG_SIZE = 224
BATCH_SIZE = 16
EPOCHS = 25
CLASSES = ["benign", "malignant", "normal"]
SEED = 42
rows = []
for cls in CLASSES:
   cls_dir = os.path.join(BASE_DIR, cls)
   for fn in os.listdir(cls_dir):
       # Mask dosyalarını hariç tut (beyaz segmentasyon maskeleri)
       if "_mask" in fn.lower():
           continue
       if fn.lower().endswith((".png",".jpg",".jpeg",".bmp",".tif",".tiff")):
           rows.append({
                "filename": os.path.join(cls_dir, fn),
                "class": cls
})
df = pd.DataFrame(rows)
trainval_df, test_df = train_test_split(
df,
test_size=0.20,
random_state=SEED,
stratify=df["class"]
)
train_df, val_df = train_test_split(
trainval_df,
test_size=0.125, 
random_state=SEED,
stratify=trainval_df["class"]
)
print("Train:", len(train_df))
print("Validation:", len(val_df))
print("Test:", len(test_df))
train_datagen = ImageDataGenerator(
rescale=1./255,
rotation_range=20,
zoom_range=0.15,
width_shift_range=0.1,
height_shift_range=0.1,
horizontal_flip=True
)
test_datagen = ImageDataGenerator(rescale=1./255)
train_gen = train_datagen.flow_from_dataframe(
train_df,
x_col="filename",
y_col="class",
target_size=(IMG_SIZE, IMG_SIZE),
class_mode="categorical",
batch_size=BATCH_SIZE,
shuffle=True,
seed=SEED
)
val_gen = test_datagen.flow_from_dataframe(
val_df,
x_col="filename",
y_col="class",
target_size=(IMG_SIZE, IMG_SIZE),
class_mode="categorical",
batch_size=BATCH_SIZE,
shuffle=False
)
test_gen = test_datagen.flow_from_dataframe(
test_df,
x_col="filename",
y_col="class",
target_size=(IMG_SIZE, IMG_SIZE),
class_mode="categorical",
batch_size=BATCH_SIZE,
shuffle=False
)
base_model = MobileNetV2(
weights="imagenet",
include_top=False,
input_shape=(IMG_SIZE, IMG_SIZE, 3)
)
base_model.trainable = False
x = GlobalAveragePooling2D()(base_model.output)
x = Dense(256, activation="relu")(x)
x = Dropout(0.5)(x)
output = Dense(3, activation="softmax")(x)
model = Model(inputs=base_model.input, outputs=output)
model.compile(
optimizer=tf.keras.optimizers.Adam(learning_rate=1e-4),
loss="categorical_crossentropy",
metrics=["accuracy"]
)
early_stop = EarlyStopping(
monitor="val_loss",
patience=5,
restore_best_weights=True
)
model.fit(
train_gen,
epochs=EPOCHS,
validation_data=val_gen,
callbacks=[early_stop]
)
loss, acc = model.evaluate(test_gen)
print(f"\nFINAL TEST Accuracy: {acc:.4f}")
y_prob = model.predict(test_gen)
y_pred = np.argmax(y_prob, axis=1)
y_true = test_gen.classes
print("\nConfusion Matrix:")
print(confusion_matrix(y_true, y_pred))
print("\nClassification Report:")
print(classification_report(y_true, y_pred, target_names=CLASSES, digits=4))
