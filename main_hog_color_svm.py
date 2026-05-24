import os
from pathlib import Path

import cv2
import numpy as np
import matplotlib.pyplot as plt

from tensorflow.keras.datasets import cifar10
from sklearn.svm import LinearSVC
from sklearn.metrics import accuracy_score, confusion_matrix, ConfusionMatrixDisplay
from sklearn.preprocessing import StandardScaler
from skimage.feature import hog


# ==============================
# Setup paths
# ==============================
BASE_DIR = Path(__file__).resolve().parent
OUTPUT_DIR = BASE_DIR / "outputs_new"
OUTPUT_DIR.mkdir(exist_ok=True)

# CIFAR-10 class names
class_names = [
    "airplane", "automobile", "bird", "cat", "deer",
    "dog", "frog", "horse", "ship", "truck"
]


# ==============================
# Load CIFAR-10 dataset
# ==============================
print("Loading CIFAR-10 dataset...")

(x_train, y_train), (x_test, y_test) = cifar10.load_data()

y_train = y_train.flatten()
y_test = y_test.flatten()

# Use subset to reduce training time
x_train = x_train[:30000]
y_train = y_train[:30000]

x_test = x_test[:5000]
y_test = y_test[:5000]

print("Training samples:", len(x_train))
print("Testing samples:", len(x_test))


# ==============================
# Save sample images
# ==============================
plt.figure(figsize=(8, 4))

for i in range(10):
    plt.subplot(2, 5, i + 1)
    plt.imshow(x_train[i])
    plt.title(class_names[y_train[i]])
    plt.axis("off")

plt.tight_layout()
plt.savefig(OUTPUT_DIR / "sample_images.png")
plt.close()


# ==============================
# Feature extraction
# HOG + Color Histogram
# ==============================
def extract_features(images):
    features = []

    for img in images:
        # 1. HOG feature: shape / edge information
        gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)

        hog_feature = hog(
            gray,
            orientations=9,
            pixels_per_cell=(8, 8),
            cells_per_block=(2, 2),
            block_norm="L2-Hys",
            feature_vector=True
        )

        # 2. Color histogram: color distribution information
        hist_r = cv2.calcHist([img], [0], None, [16], [0, 256]).flatten()
        hist_g = cv2.calcHist([img], [1], None, [16], [0, 256]).flatten()
        hist_b = cv2.calcHist([img], [2], None, [16], [0, 256]).flatten()

        color_hist = np.concatenate([hist_r, hist_g, hist_b])
        color_hist = color_hist / (color_hist.sum() + 1e-7)

        # 3. Combine HOG + Color Histogram
        combined_feature = np.concatenate([hog_feature, color_hist])
        features.append(combined_feature)

    return np.array(features)


print("Extracting HOG + Color Histogram features...")

x_train_features = extract_features(x_train)
x_test_features = extract_features(x_test)

print("Feature vector size:", x_train_features.shape[1])


# ==============================
# Feature scaling
# ==============================
scaler = StandardScaler()

x_train_features = scaler.fit_transform(x_train_features)
x_test_features = scaler.transform(x_test_features)


# ==============================
# Train SVM model
# ==============================
print("Training SVM model...")

model = LinearSVC(max_iter=10000, C=1.0)
model.fit(x_train_features, y_train)


# ==============================
# Prediction and evaluation
# ==============================
print("Evaluating model...")

y_pred = model.predict(x_test_features)

accuracy = accuracy_score(y_test, y_pred)

print("Improved Model: HOG + Color Histogram + SVM")
print(f"Model Accuracy: {accuracy * 100:.2f}%")


# ==============================
# Save confusion matrix
# ==============================
cm = confusion_matrix(y_test, y_pred)

disp = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=class_names
)

fig, ax = plt.subplots(figsize=(10, 10))
disp.plot(ax=ax, xticks_rotation=45)
plt.title("Confusion Matrix - HOG + Color Histogram + SVM")
plt.tight_layout()
plt.savefig(OUTPUT_DIR / "confusion_matrix.png")
plt.close()


# ==============================
# Save prediction results
# ==============================
plt.figure(figsize=(10, 6))

for i in range(12):
    plt.subplot(3, 4, i + 1)
    plt.imshow(x_test[i])
    plt.title(
        f"True: {class_names[y_test[i]]}\nPred: {class_names[y_pred[i]]}",
        fontsize=8
    )
    plt.axis("off")

plt.tight_layout()
plt.savefig(OUTPUT_DIR / "prediction_results.png")
plt.close()


# ==============================
# Save model report
# ==============================
report = f"""
Improved Model Report

Model: Linear SVM
Dataset: CIFAR-10
Feature Extraction:
- HOG Feature
- Color Histogram

Training Samples: {len(x_train)}
Testing Samples: {len(x_test)}
Feature Vector Size: {x_train_features.shape[1]}
Accuracy: {accuracy * 100:.2f}%

Description:
This experiment improves the baseline SVM approach by using handcrafted image features.

HOG features are used to extract shape and edge orientation information.
Color histograms are used to capture color distribution from RGB channels.
Both features are combined and normalized before training the SVM classifier.

This approach is expected to perform better than raw grayscale pixel features because it provides more meaningful visual information for image classification.
"""

with open(OUTPUT_DIR / "model_report.txt", "w", encoding="utf-8") as file:
    file.write(report)


print("Training completed.")
print("Results are saved in the outputs_new folder.")