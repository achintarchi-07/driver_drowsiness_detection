import tensorflow as tf
from tensorflow.keras import Sequential
from tensorflow.keras.layers import *

IMG_SIZE = (64, 64)
BATCH_SIZE = 32

print("Loading datasets...")

train_ds = tf.keras.utils.image_dataset_from_directory(
    "../dataset/data/train",
    image_size=IMG_SIZE,
    batch_size=BATCH_SIZE
)

val_ds = tf.keras.utils.image_dataset_from_directory(
    "../dataset/data/val",
    image_size=IMG_SIZE,
    batch_size=BATCH_SIZE
)

print("Building model...")

model = Sequential([
    Input(shape=(64, 64, 3)),

    Rescaling(1./255),

    Conv2D(32, (3,3), activation='relu'),
    MaxPooling2D(),

    Conv2D(64, (3,3), activation='relu'),
    MaxPooling2D(),

    Conv2D(128, (3,3), activation='relu'),
    MaxPooling2D(),

    Flatten(),

    Dense(128, activation='relu'),

    Dense(1, activation='sigmoid')
])

print("Model created successfully!")

model.summary()

model.compile(
    optimizer='adam',
    loss='binary_crossentropy',
    metrics=['accuracy']
)

history = model.fit(
    train_ds,
    validation_data=val_ds,
    epochs=5
)

from sklearn.metrics import confusion_matrix 
import seaborn as sns
import numpy as np

y_true = []
y_pred = []

for images, labels in val_ds:
    preds = model.predict(images, verbose=0)

    y_true.extend(labels.numpy())

    y_pred.extend((preds > 0.5).astype(int).flatten())

cm = confusion_matrix(y_true, y_pred)
plt.figure(figsize=(10, 8))
sns.heatmap(cm, annot=True, fmt='d')
plt.title('Confusion Matrix')
plt.xlabel('Predicted')
plt.ylabel('Actual')
plt.savefig('../results/confusion_matrix.png')
plt.show()

from sklearn.metrics import classification_report

print(
    classification_report(
        y_true,
        y_pred,
        target_names=['Closed Eye', 'Open Eye']
    )
)

loss, acc = model.evaluate(val_ds)

print(f"\nFinal Validation Accuracy: {acc*100:.2f}%")

import matplotlib.pyplot as plt

plt.plot(history.history['accuracy'])
plt.plot(history.history['val_accuracy'])

plt.title('Model Accuracy')
plt.ylabel('Accuracy')
plt.xlabel('Epoch')

plt.legend(['Train', 'Validation'])

plt.savefig('../results/accuracy.png')
plt.show()

plt.plot(history.history['loss'])
plt.plot(history.history['val_loss'])

plt.title('Model Loss')
plt.ylabel('Loss')
plt.xlabel('Epoch')

plt.legend(['Train', 'Validation'])

plt.savefig('../results/loss.png')
plt.show()

model.save("../models/eye_drowsiness_model.keras")

print("Model Saved Successfully!")