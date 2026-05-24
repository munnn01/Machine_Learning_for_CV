import os
import cv2
import numpy as np
import matplotlib.pyplot as plt

from tensorflow.keras.datasets import cifar10
from sklearn.svm import LinearSVC
from sklearn.metrics import accuracy_score, confusion_matrix, ConfusionMatrixDisplay
from sklearn.preprocessing import StandardScaler

# Create output folder
os.makedirs("outputs", exist_ok=True)

# CIFAR-10 class names
class_names = [
    "airplane", "automobile", "bird", "cat", "deer",
    "dog", "frog", "horse", "ship", "truck"
]

# 1. Load CIFAR-10 dataset
(x_train, y_train), (x_test, y_test) = cifar10.load_data()

y_train = y_train.flatten()
y_test = y_test.flatten()

# 2. Use a smaller subset to make training faster
x_train = x_train[:5000]
y_train = y_train[:5000]

x_test = x_test[:1000]
y_test = y_test[:1000]

# 3. Visualize sample images
plt.figure(figsize=(8, 4))
for i in range(10):
    plt.subplot(2, 5, i + 1)
    plt.imshow(x_train[i])
    plt.title(class_names[y_train[i]])
    plt.axis("off")

plt.tight_layout()
plt.savefig("outputs/sample_images.png")
plt.close()

# 4. Convert images to grayscale and flatten
def preprocess_images(images):
    processed = []

    for img in images:
        gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
        gray = cv2.resize(gray, (32, 32))
        flat = gray.flatten()
        processed.append(flat)

    return np.array(processed)

x_train_features = preprocess_images(x_train)
x_test_features = preprocess_images(x_test)

# 5. Normalize features
scaler = StandardScaler()
x_train_features = scaler.fit_transform(x_train_features)
x_test_features = scaler.transform(x_test_features)

# 6. Train SVM model
model = LinearSVC(max_iter=5000)
model.fit(x_train_features, y_train)

# 7. Make predictions
y_pred = model.predict(x_test_features)

# 8. Evaluate model
accuracy = accuracy_score(y_test, y_pred)
print(f"Model Accuracy: {accuracy * 100:.2f}%")

# 9. Save confusion matrix
cm = confusion_matrix(y_test, y_pred)

disp = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=class_names
)

fig, ax = plt.subplots(figsize=(10, 10))
disp.plot(ax=ax, xticks_rotation=45)
plt.title("Confusion Matrix - SVM Image Classification")
plt.savefig("outputs/confusion_matrix.png")
plt.close()

# 10. Visualize prediction results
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
plt.savefig("outputs/prediction_results.png")
plt.close()

print("Training completed. Results are saved in the outputs folder.")