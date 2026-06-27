import tensorflow as tf
import numpy as np
from sklearn.metrics import (
    confusion_matrix,
    classification_report
)
import seaborn as sns
import matplotlib.pyplot as plt

# Load trained model
model = tf.keras.models.load_model(
    "../models/eye_drowsiness_model.keras"
)

# Load test dataset
test_ds = tf.keras.utils.image_dataset_from_directory(
    "../dataset/data/test",
    image_size=(64, 64),
    batch_size=32,
    shuffle=False
)

# Store actual labels
y_true = []

for images, labels in test_ds:
    y_true.extend(labels.numpy())

y_true = np.array(y_true)

# Predict
predictions = model.predict(test_ds)

# Convert probabilities into 0 or 1
y_pred = (predictions > 0.5).astype(int).flatten()

# Confusion Matrix
cm = confusion_matrix(y_true, y_pred)

print("\nConfusion Matrix:")
print(cm)

# Classification Report
print("\nClassification Report:")
print(
    classification_report(
        y_true,
        y_pred,
        target_names=test_ds.class_names
    )
)

# Plot Confusion Matrix
plt.figure(figsize=(6, 5))

sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=test_ds.class_names,
    yticklabels=test_ds.class_names
)

plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.title("Confusion Matrix")

plt.savefig("../results/confusion_matrix.png")

plt.show()