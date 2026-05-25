# Feature-Based Image Classification with Linear SVM
## Overview

This project demonstrates how traditional machine learning can be applied to computer vision tasks.

The main task is image classification on the CIFAR-10 dataset using a Support Vector Machine (SVM).  
The project includes two experiments:

1. **Baseline model**: Grayscale image + raw pixel features + Linear SVM  
2. **Improved model**: HOG features + Color Histogram + Linear SVM

The baseline model achieved **16.60% accuracy**, which shows the limitation of using raw pixel values for complex image classification tasks.

---

## Technologies Used

- Python
- OpenCV
- NumPy
- Matplotlib
- Scikit-learn
- TensorFlow / Keras
- Scikit-image

---

## Project Structure

```text
Machine_Learning_for_CV
├── main.py
├── main_hog_color_svm.py
├── outputs
│   ├── sample_images.png
│   ├── confusion_matrix.png
│   └── prediction_results.png
├── outputs_new
│   ├── sample_images.png
│   ├── confusion_matrix.png
│   ├── prediction_results.png
│   └── model_report.txt
└── README.md
```

---

## Dataset

This project uses the CIFAR-10 dataset.

CIFAR-10 contains 10 image classes:

- Airplane
- Automobile
- Bird
- Cat
- Deer
- Dog
- Frog
- Horse
- Ship
- Truck

Each image has a size of `32x32` pixels.

---

## Experiment 1: Baseline SVM Model

The baseline model is implemented in:

```text
main.py
```

### Method

The baseline pipeline is:

```text
RGB Image
→ Grayscale Conversion
→ Flatten Raw Pixel Values
→ Feature Scaling
→ Linear SVM Classification
→ Evaluation
```

Each image is converted to grayscale and flattened into a one-dimensional feature vector.  
The feature vector is then normalized and passed into a Linear SVM classifier.

### Baseline Result

The baseline model achieved:

```text
Accuracy: 16.60%
```

This result is low because raw pixel values do not describe object shape, texture, or color distribution effectively.  
However, this experiment is useful because it demonstrates the basic machine learning workflow for computer vision.

---

## Experiment 2: Improved Feature-Based SVM Model

The improved model is implemented in:

```text
main_hog_color_svm.py
```

The results are saved in:

```text
outputs_new
```

### Method

The improved pipeline is:

```text
RGB Image
→ HOG Feature Extraction
→ Color Histogram Extraction
→ Feature Concatenation
→ Feature Scaling
→ Linear SVM Classification
→ Evaluation
```

### HOG Feature

HOG stands for Histogram of Oriented Gradients.  
It extracts shape and edge orientation information from the image.

This helps the model understand object structures better than raw pixel values.

### Color Histogram

Color histogram captures the distribution of colors in the image.  
This is useful because CIFAR-10 images contain important color information.

For example, ships, airplanes, animals, and vehicles often have different color patterns.

### Why This Improves the Baseline

The baseline model only uses grayscale raw pixels, so it loses color information and does not capture strong visual features.

The improved model uses:

- **HOG** for shape and edge information
- **Color Histogram** for color distribution
- **SVM** for classification

This makes the feature representation more meaningful for image classification.

---

## Output Results

### Baseline Outputs

| Output File | Description |
|---|---|
| `outputs/sample_images.png` | Sample images from CIFAR-10 |
| `outputs/confusion_matrix.png` | Confusion matrix of the baseline SVM model |
| `outputs/prediction_results.png` | Prediction results of the baseline model |

### Improved Outputs

| Output File | Description |
|---|---|
| `outputs_new/sample_images.png` | Sample images from CIFAR-10 |
| `outputs_new/confusion_matrix.png` | Confusion matrix of the improved model |
| `outputs_new/prediction_results.png` | Prediction results of the improved model |
| `outputs_new/model_report.txt` | Report of the improved model |

---

## Sample Results

### Baseline Prediction Results

![Baseline Prediction Results](outputs/prediction_results.png)

### Baseline Confusion Matrix

![Baseline Confusion Matrix](outputs/confusion_matrix.png)

### Improved Prediction Results

![Improved Prediction Results](outputs_new/prediction_results.png)

### Improved Confusion Matrix

![Improved Confusion Matrix](outputs_new/confusion_matrix.png)

---

## Summary

This module introduces traditional machine learning for computer vision.

The baseline model achieved **16.60% accuracy** using grayscale raw pixel features and Linear SVM.  
Although the accuracy is low, the project successfully demonstrates the full machine learning workflow, including data preprocessing, feature extraction, model training, prediction, and evaluation.

To improve the baseline, this project proposes and implements a stronger feature extraction approach using **HOG features** and **color histograms** before training the SVM classifier.
